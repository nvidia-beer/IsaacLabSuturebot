"""Check eight physical worlds through the native Isaac Lab environment lifecycle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from isaaclab_suturebot.checkpoints import configure_control, stereo_observation_metadata
from isaaclab_suturebot.control import control_contract, proprioception_dimension, teacher_dimension
from isaaclab_suturebot.tasks.env import SutureEnv
from isaaclab_suturebot.tasks.env_cfg import SutureStereoEnvCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-mode", choices=("free_needle", "physical_grasp"), default="physical_grasp")
    parser.add_argument("--gate", default="outputs/scaling.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/native_smoke"))
    parser.add_argument("--render-appearance", choices=("surgical", "minimal"), default="surgical")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = SutureStereoEnvCfg()
    configure_control(cfg, control_mode=args.control_mode)
    cfg.scaling_report = args.gate
    cfg.render_appearance = args.render_appearance
    cfg.episode_length_s = 0.1
    cfg.worker_log_dir = str(args.output / "workers")
    env = SutureEnv(cfg)
    try:
        observations, _ = env.reset()
        before = env.suture_solver.step_count
        timeout_seen = False
        for _ in range(8):
            observations, reward, terminal, time_out, extras = env.step(
                torch.zeros((8, cfg.action_space), device=env.device)
            )
            assert torch.isfinite(reward).all()
            assert not (terminal & time_out).any()
            timeout_seen |= bool(time_out.any())
            assert all(torch.isfinite(value).all() for value in extras["log"].values())
        assert env.suture_solver.step_count - before == 8
        assert observations["stereo_rgb"].shape == (8, 6 * cfg.stereo_history, cfg.image_height, cfg.image_width)
        assert observations["policy"].shape == (8, teacher_dimension(cfg.control_mode))
        assert observations["proprioception"].shape == (8, proprioception_dimension(cfg.control_mode))
        pixels = env.stereo_images()
        eye_difference = float(np.abs(pixels[:, 0].astype(float) - pixels[:, 1]).mean())
        assert eye_difference > 0
        assert timeout_seen
        env.renderer.save_preview(env.snapshots, args.output / "stereo.png")
        appearance = env.renderer.appearance_metadata()
        diagnostics = env.renderer.diagnostics()
        reset_counts = [int(snapshot["reset_count"]) for snapshot in env.snapshots]
        physical_times = [float(snapshot["diagnostics"]["physical_time_s"]) for snapshot in env.snapshots]
        thread_worlds = diagnostics.get("visual_thread", [])
        if thread_worlds:
            assert len(thread_worlds) == env.num_envs
            for world, reset_count, physical_time in zip(thread_worlds, reset_counts, physical_times, strict=True):
                assert world is not None
                assert world["reset_count"] == reset_count
                assert np.isclose(world["physical_time_s"], physical_time, rtol=0, atol=1e-10)
        assert env.renderer.model is not env.suture_solver.model
        expected_bodies = len(env.geometry["rigid_body_labels"]) if cfg.control_mode == "physical_grasp" else 1
        assert env.suture_solver.model.body_count == env.num_envs * expected_bodies
        assert env.renderer.state.body_q.shape[0] == env.renderer.model.body_count
        report = {
            "num_envs": env.num_envs,
            "control_contract": control_contract(cfg.control_mode),
            "physical_steps": env.suture_solver.step_count - before,
            "manager": env.sim.physics_manager.__name__,
            "obs_shapes": {key: list(value.shape) for key, value in observations.items()},
            "time_limit_resets": timeout_seen,
            "mean_eye_difference": eye_difference,
            "camera": stereo_observation_metadata(
                env.renderer.camera.metadata(), cfg.stereo_history, appearance=appearance
            ),
            "render_appearance": appearance,
            "scene": env.renderer.scene_metadata(),
            "renderer_diagnostics": diagnostics,
            "snapshot_reset_counts": reset_counts,
            "snapshot_physical_time_s": physical_times,
            "visual_thread_matches_snapshot_times_and_resets": True if thread_worlds else None,
            "render_model_separate_from_physics_mirror": True,
            "physics_mirror_body_count": env.suture_solver.model.body_count,
            "render_body_count": env.renderer.model.body_count,
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("NATIVE_SMOKE_RESULT", json.dumps(report))
    finally:
        env.close()


if __name__ == "__main__":
    main()
