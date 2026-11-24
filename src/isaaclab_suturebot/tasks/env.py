"""Native DirectRLEnv, with physical stepping delegated by NewtonSutureManager."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.physics import PhysicsEvent
from isaaclab_newton.physics import NewtonBuilderCfg, NewtonManager
from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

from isaaclab_suturebot.control import action_dimension, proprioception_dimension, teacher_dimension
from isaaclab_suturebot.curriculum import TaskProgress
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.physics import NewtonSutureManager, populate_worker_worlds
from isaaclab_suturebot.rendering import StereoCamera, StereoRenderer
from isaaclab_suturebot.scaling import validate_gate
from isaaclab_suturebot.stereo_history import StereoHistory
from isaaclab_suturebot.terminal_evidence import terminal_snapshot

from .env_cfg import SutureEnvCfg


def completed_episode_log(metrics, completed, time_out, *, device):
    """Log counts/sums for completed worlds; never average active-step success.

    RSL-RL concatenates the per-episode rate vectors across termination batches
    before averaging, so their rates are weighted by completed episodes. Count
    and error-sum diagnostics remain scalar batch summaries.
    """
    selected = np.asarray(completed, dtype=bool)
    if not selected.any():
        return {}
    values = {
        "completed_episodes": int(selected.sum()),
        "completed_successes": int(np.asarray(metrics["success"])[selected].sum()),
        "completed_failures": int(np.asarray(metrics["failure"])[selected].sum()),
        "completed_timeouts": int(np.asarray(time_out, dtype=bool)[selected].sum()),
        "success_rate": np.asarray(metrics["success"], dtype=np.float32)[selected],
        "failure_rate": np.asarray(metrics["failure"], dtype=np.float32)[selected],
        "timeout_rate": np.asarray(time_out, dtype=np.float32)[selected],
    }
    for key, value in metrics.items():
        if key in ("success", "failure"):
            continue
        array = np.asarray(value)[selected]
        if array.dtype.kind not in "bifu":
            continue
        if array.dtype.kind == "b":
            values[f"{key}_count"] = int(array.sum())
            continue
        finite = np.isfinite(array)
        values[f"{key}_sum"] = float(array[finite].sum())
        values[f"{key}_valid_count"] = int(finite.sum())
        values[f"{key}_missing_count"] = int((~finite).sum())
    return {key: torch.as_tensor(value, device=device, dtype=torch.float32) for key, value in values.items()}


class SutureEnv(DirectRLEnv):
    cfg: SutureEnvCfg

    def __init__(self, cfg: SutureEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.action_space = action_dimension(cfg.control_mode)
        cfg.observation_space = cfg.state_space = teacher_dimension(cfg.control_mode)
        self.pool = None
        self.renderer = None
        self._task_result = None
        self._stereo_cache = None
        self._stereo_step = 0
        self._stereo_history = StereoHistory(cfg.scene.num_envs, cfg.stereo_history)
        if type(cfg.teacher_action_history) is not bool:
            raise ValueError("teacher_action_history must be boolean")
        if cfg.render_appearance not in ("surgical", "minimal"):
            raise ValueError("render_appearance must be 'surgical' or 'minimal'")
        try:
            super().__init__(cfg, render_mode, **kwargs)
            self.suture_solver = NewtonManager._solver
            self.progress = TaskProgress(
                self.num_envs,
                stage=cfg.stage,
                geometry=self.geometry,
                control_mode=cfg.control_mode,
                grasp_contact_force_threshold_n=cfg.grasp_contact_force_threshold_n,
            )
            # The camera/teacher groups coexist for asymmetric PPO/distillation.
            self.single_observation_space = gym.spaces.Dict(
                {
                    "policy": gym.spaces.Box(-np.inf, np.inf, (teacher_dimension(cfg.control_mode),), np.float32),
                    "critic": gym.spaces.Box(-np.inf, np.inf, (teacher_dimension(cfg.control_mode),), np.float32),
                    "teacher_state": gym.spaces.Box(
                        -np.inf, np.inf, (teacher_dimension(cfg.control_mode),), np.float32
                    ),
                    "proprioception": gym.spaces.Box(
                        -np.inf, np.inf, (proprioception_dimension(cfg.control_mode),), np.float32
                    ),
                }
            )
            if cfg.stereo:
                self.single_observation_space["stereo_rgb"] = gym.spaces.Box(
                    0, 1, (6 * cfg.stereo_history, cfg.image_height, cfg.image_width), np.float32
                )
            self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        except BaseException:
            if self.pool is not None:
                self.pool.close()
            raise

    @property
    def snapshots(self):
        return self.suture_solver.observations

    def _setup_scene(self):
        if self.cfg.decimation != 1 or self.cfg.sim.physics.num_substeps != 1:
            raise ValueError("Worker backend requires decimation=1 and physics.num_substeps=1; use worker_substeps.")
        config = SutureSceneConfig(
            device=self.device,
            control_mode=self.cfg.control_mode,
            frame_dt=self.physics_dt,
            substeps=self.cfg.worker_substeps,
            reset_position_noise_m=self.cfg.reset_position_noise_m,
            seed=self.cfg.seed or 0,
        )
        validate_gate(self.cfg.scaling_report, num_envs=self.num_envs, config=config, device=self.device)
        self.pool = ParallelSutureScenes(config, num_envs=self.num_envs, log_dir=self.cfg.worker_log_dir)
        self.geometry = self.pool.geometry()
        NewtonSutureManager.register_pool(self.pool)
        self._model_init_handle = self.sim.physics_manager.register_callback(
            self._on_model_init, PhysicsEvent.MODEL_INIT
        )

    def _on_model_init(self, _payload):
        builder = self.sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=self.cfg.sim.physics))
        if builder.body_count or builder.particle_count:
            raise RuntimeError("SutureEnv requires an empty stage before adding worker scene mirrors.")
        populate_worker_worlds(builder, self.geometry, self.num_envs, control_mode=self.cfg.control_mode)
        # Isaac Lab's pinned Newton 1.6 backend snapshots legacy deformable
        # ranges from the builder. Newton 1.8 removed those fields. This scene
        # constructs its particle mirrors directly, so supply their exact
        # ranges locally; no installed Isaac Lab/Newton package is patched.
        count = len(self.geometry["tissue_rest_positions"])
        for family in ("cloth", "soft"):
            setattr(builder, f"_{family}_label", [])
            setattr(builder, f"_{family}_particle_start", [])
            setattr(builder, f"_{family}_particle_end", [])
        builder._soft_label = [f"/World/envs/env_{i}/Tissue" for i in range(self.num_envs)]
        builder._soft_particle_start = [i * count for i in range(self.num_envs)]
        builder._soft_particle_end = [(i + 1) * count for i in range(self.num_envs)]
        NewtonManager._num_envs = self.num_envs

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clamp(-1, 1)
        self._stereo_step += 1
        self._task_result = None
        self._stereo_cache = None

    def _apply_action(self):
        self.suture_solver.actions[:] = self.actions.detach().cpu().numpy()

    def _evaluate_task(self):
        if self._task_result is None:
            self._task_result = self.progress.update(self.snapshots, self.actions.detach().cpu().numpy())
            _, _, metrics = self._task_result
            # Preserve terminal event evidence before DirectRLEnv resets worlds.
            self.extras["suturebot"] = {key: np.asarray(value).copy() for key, value in metrics.items()}
        return self._task_result

    def _get_dones(self):
        _, terminated, metrics = self._evaluate_task()
        terminal = torch.as_tensor(terminated, device=self.device)
        # DirectRLEnv has already counted the accepted control step here.
        time_out = (self.episode_length_buf >= self.max_episode_length) & ~terminal
        completed = (terminal | time_out).detach().cpu().numpy()
        # DirectRLEnv returns observations only after resetting these worlds.
        # Replace this per-step mapping so an active world cannot inherit an
        # earlier episode's evidence; values contain no views into worker arrays.
        self.extras["suturebot_terminal"] = {
            int(index): terminal_snapshot(self.snapshots[index], metrics, index) for index in np.flatnonzero(completed)
        }
        self.extras["log"] = completed_episode_log(
            metrics,
            completed,
            time_out.detach().cpu().numpy(),
            device=self.device,
        )
        return terminal, time_out

    def _get_rewards(self):
        reward, _, _ = self._evaluate_task()
        return torch.as_tensor(reward, device=self.device)

    def _get_observations(self):
        actions = self.actions.detach().cpu().numpy()
        state = torch.as_tensor(
            teacher_states(
                self.progress.features(self.snapshots, actions),
                action_history=self.cfg.teacher_action_history,
                control_mode=getattr(self.cfg, "control_mode", "free_needle"),
            ),
            device=self.device,
        )
        proprio = torch.as_tensor(self.progress.proprioception(self.snapshots, actions), device=self.device)
        result = {"policy": state, "critic": state, "teacher_state": state, "proprioception": proprio}
        if self.cfg.stereo:
            pixels = self._stereo_history.update(self.stereo_images(), step=self._stereo_step)
            rgb = torch.as_tensor(pixels, device=self.device, dtype=torch.float32).div_(255)
            # Oldest-to-newest frame, then left RGB/right RGB within each frame.
            result["stereo_rgb"] = rgb.permute(0, 1, 2, 5, 3, 4).reshape(
                self.num_envs, 6 * self.cfg.stereo_history, self.cfg.image_height, self.cfg.image_width
            )
        return result

    def stereo_images(self):
        if self.renderer is None:
            camera = None
            if self.cfg.camera_source == "recording":
                from isaaclab_suturebot.data import load_recording

                recording = load_recording()
                native_from_recording = np.linalg.inv(np.asarray(recording.manifest["phantom"]["T_world_from_native"]))
                camera = StereoCamera.from_recording(
                    recording,
                    frame=self.cfg.recording_frame,
                    width=self.cfg.image_width,
                    height=self.cfg.image_height,
                    world_from_recording=native_from_recording,
                )
            elif self.cfg.camera_source != "auto":
                raise ValueError("camera_source must be 'auto' or 'recording'.")
            self.renderer = StereoRenderer(
                self.geometry,
                self.num_envs,
                camera=camera,
                width=self.cfg.image_width,
                height=self.cfg.image_height,
                auto_distance_scale=self.cfg.camera_distance_scale,
                appearance=self.cfg.render_appearance,
                device=self.device,
            )
        if self._stereo_cache is None:
            self._stereo_cache = self.renderer.render(self.snapshots)
        return self._stereo_cache

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = env_ids.detach().cpu().tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)
        self.suture_solver.reset_worlds(ids)
        self.suture_solver.synchronize_state(NewtonManager.get_state_0())
        self.progress.reset(ids)
        self._stereo_history.reset(ids)
        self.actions[ids] = 0
        self._stereo_cache = None

    def close(self):
        try:
            super().close()
        finally:
            if self.pool is not None:
                self.pool.close()
            self.renderer = None
