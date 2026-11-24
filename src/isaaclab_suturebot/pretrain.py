"""Optional geometric-reference behavior cloning before ordinary PPO training.

Collection executes finite servo actions through the real parallel physics workers.
CPU fitting initializes the installed PPO actor, critic and optimizer; it is not a
PPO-trained policy and demonstration success is not learned-policy success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from isaaclab_suturebot.curriculum import STAGES, STATE_DIM, TaskProgress
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.reference_rollout import (
    FrozenStateRollout,
    rollout_commands,
    validate_rollout_options,
    validate_rollout_provenance,
)
from isaaclab_suturebot.terminal_evidence import extraction_success_requirements, terminal_evidence
from isaaclab_suturebot.train import prepare_output_directory

DATASET_SCHEMA = 2
LEGACY_ARRAY_FIELDS = ("states", "actions", "rewards", "returns", "dones", "episode_ids", "env_ids", "steps")
ARRAY_FIELDS = (*LEGACY_ARRAY_FIELDS, "executed_actions")
ACTION_SEMANTICS = {
    "actions": "clean_reference_labels",
    "executed_actions": "actual_clipped_solver_commands",
    "previous_action_features": "previous_executed_actions",
    "rewards_and_returns": "executed_actions",
}


def exploration_actions(labels, *, noise_std, rng):
    """Copy clean labels, add independent Gaussian noise, then clip servo inputs."""
    labels = np.asarray(labels, dtype=np.float32)
    if labels.ndim != 2 or labels.shape[1] != 6 or not np.isfinite(labels).all() or np.any(np.abs(labels) > 1):
        raise ValueError("Reference labels must be finite bounded [N,6] actions")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Action noise standard deviation must be finite and nonnegative")
    if noise_std == 0:
        return labels.copy()
    return np.clip(labels + rng.normal(0, noise_std, labels.shape), -1, 1).astype(np.float32)


def discounted_returns(rewards, episode_ids, gamma=0.995):
    """Finite-horizon Monte Carlo returns, keeping interleaved worlds separate."""
    rewards = np.asarray(rewards, dtype=np.float64)
    episode_ids = np.asarray(episode_ids)
    if rewards.ndim != 1 or episode_ids.shape != rewards.shape or not np.isfinite(rewards).all():
        raise ValueError("Returns require finite rewards and matching episode IDs")
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("Discount must lie in [0,1]")
    values = np.empty_like(rewards)
    running = {}
    for index in range(len(rewards) - 1, -1, -1):
        episode = int(episode_ids[index])
        running[episode] = rewards[index] + gamma * running.get(episode, 0.0)
        values[index] = running[episode]
    return values.astype(np.float32)


def validate_dataset(arrays, metadata):
    """Reject malformed demonstrations before an optimizer sees their labels."""
    schema = metadata.get("schema_version")
    if type(schema) is not int or schema not in (1, DATASET_SCHEMA) or metadata.get("stage") not in STAGES:
        raise ValueError("Reference dataset requires a recognized schema and curriculum stage")
    if not isinstance(metadata.get("solver_fingerprint"), str) or not metadata["solver_fingerprint"]:
        raise ValueError("Reference dataset lacks solver provenance")
    if not isinstance(metadata.get("runtime_identity"), dict) or not metadata.get("collection_method"):
        raise ValueError("Reference dataset lacks runtime and collection provenance")
    fields = LEGACY_ARRAY_FIELDS if schema == 1 else ARRAY_FIELDS
    if set(arrays) != set(fields):
        raise ValueError("Reference dataset has missing or unexpected arrays")
    count = len(arrays["states"])
    if count < 1 or arrays["states"].shape != (count, STATE_DIM) or arrays["actions"].shape != (count, 6):
        raise ValueError("Reference states/actions must be nonempty [N,43] and [N,6]")
    if any(arrays[name].shape != (count,) for name in LEGACY_ARRAY_FIELDS[2:]):
        raise ValueError("Reference transition arrays must have the same length")
    if any(not np.isfinite(arrays[name]).all() for name in ("states", "actions", "rewards", "returns")):
        raise ValueError("Reference dataset contains nonfinite states, actions or rewards")
    if np.any(np.abs(arrays["actions"]) > 1):
        raise ValueError("Reference action labels must be bounded clean reference commands")
    if schema == 2:
        executed = arrays["executed_actions"]
        if executed.shape != (count, 6) or not np.isfinite(executed).all() or np.any(np.abs(executed) > 1):
            raise ValueError("Executed actions must be finite bounded [N,6] solver commands")
        if metadata.get("action_semantics") != ACTION_SEMANTICS:
            raise ValueError("Schema 2 must distinguish expert labels from executed actions")
        noise_std = metadata.get("action_noise_std")
        if (
            type(noise_std) not in (int, float)
            or not np.isfinite(noise_std)
            or noise_std < 0
            or metadata.get("reference") not in ("clock", "feedback")
            or (noise_std > 0 and metadata["reference"] != "feedback")
        ):
            raise ValueError("Action exploration requires finite nonnegative noise and a feedback reference")
        if noise_std > 0 and (type(metadata.get("action_noise_seed")) is not int or metadata["action_noise_seed"] < 0):
            raise ValueError("Noisy reference datasets must identify their nonnegative action-noise seed")
        mixture = metadata.get("rollout_mixture")
        if mixture is not None:
            validate_rollout_provenance(mixture, metadata)
        pure_reference = mixture is None or mixture["reference_fraction"] == 1
        if noise_std == 0 and pure_reference and not np.array_equal(executed, arrays["actions"]):
            raise ValueError("Noiseless collections must execute their clean reference labels exactly")
    if arrays["dones"].dtype != np.bool_:
        raise ValueError("Reference terminal flags must be boolean")
    for name in ("episode_ids", "env_ids", "steps"):
        if arrays[name].dtype.kind not in "iu" or np.any(arrays[name] < 0):
            raise ValueError("Reference transition identifiers must be nonnegative integers")
    episodes = metadata.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != len(np.unique(arrays["episode_ids"])):
        raise ValueError("Reference dataset requires one outcome record per episode")
    by_id = {item["episode_id"]: item for item in episodes}
    if len(by_id) != len(episodes):
        raise ValueError("Reference episode outcomes contain duplicate identifiers")
    for episode in np.unique(arrays["episode_ids"]):
        rows = np.flatnonzero(arrays["episode_ids"] == episode)
        if not np.array_equal(arrays["steps"][rows], np.arange(len(rows))):
            raise ValueError("Reference episode steps must be consecutive from zero")
        if not arrays["dones"][rows[-1]] or arrays["dones"][rows[:-1]].any():
            raise ValueError("Every stored episode must end exactly once")
        outcome = by_id.get(int(episode))
        if outcome is None or outcome["steps"] != len(rows):
            raise ValueError("Reference outcome does not match its transition count")
        if not np.all(arrays["env_ids"][rows] == outcome["env_id"]):
            raise ValueError("Reference episode mixes physical worlds")
        if schema == 2 and (
            np.any(arrays["states"][rows[0], 30:36] != 0)
            or not np.array_equal(arrays["states"][rows[1:], 30:36], arrays["executed_actions"][rows[:-1]])
        ):
            raise ValueError("Teacher action history must match executed actions and be zero after reset")
    expected = discounted_returns(arrays["rewards"], arrays["episode_ids"], metadata["discount"])
    if not np.allclose(arrays["returns"], expected, rtol=1e-5, atol=1e-5):
        raise ValueError("Stored returns disagree with rewards and episode boundaries")


def require_new_dataset_path(path):
    """Reject either occupied artifact before collection or dataset serialization."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Reference dataset output must end in .npz")
    for artifact in (path, path.with_suffix(".json")):
        if artifact.exists() or artifact.is_symlink():
            raise ValueError(f"Dataset output already exists: {artifact}. Choose a new --dataset path.")
    return path


@contextmanager
def _new_artifact_pair(primary, sidecar):
    """Exclusive creation also protects against a collision after preflight."""
    created = []
    try:
        for path in (primary, sidecar):
            stream = path.open("xb")
            created.append((path, stream))
        yield created[0][1], created[1][1]
    except BaseException:
        for path, stream in created:
            stream.close()
            path.unlink()
        raise
    finally:
        for _, stream in created:
            stream.close()


def save_dataset(path, arrays, metadata):
    path = require_new_dataset_path(path)
    validate_dataset(arrays, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(metadata, allow_nan=False)
    sidecar = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()
    with _new_artifact_pair(path, path.with_suffix(".json")) as (stream, metadata_stream):
        np.savez_compressed(stream, **arrays, metadata=np.asarray(encoded))
        metadata_stream.write(sidecar)


def load_dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files if name != "metadata"}
        metadata = json.loads(str(archive["metadata"].item()))
    validate_dataset(arrays, metadata)
    return arrays, metadata


def collect_reference(
    path,
    *,
    gate,
    stage="exit",
    num_envs=8,
    episodes_per_env=4,
    episode_seconds=12.0,
    device="cuda:0",
    seed=42,
    gamma=0.995,
    reset_position_noise_m=None,
    reference="clock",
    action_noise_std=0.0,
    rollout_checkpoint=None,
    reference_fraction=None,
):
    """Collect accepted physical transitions; resets are the only pose initialization."""
    path = require_new_dataset_path(path)
    from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

    from isaaclab_suturebot.feedback_reference import FeedbackReferenceController
    from isaaclab_suturebot.reference import ReferenceController
    from isaaclab_suturebot.scaling import validate_gate

    if num_envs < 8 or episodes_per_env < 1 or stage not in STAGES:
        raise ValueError("Reference collection requires at least eight scenes and positive episode counts")
    if not np.isfinite(episode_seconds) or episode_seconds <= 0:
        raise ValueError("Episode duration must be positive and finite")
    if reference not in ("clock", "feedback"):
        raise ValueError("Reference must be clock or feedback")
    if not np.isfinite(action_noise_std) or action_noise_std < 0:
        raise ValueError("Action noise standard deviation must be finite and nonnegative")
    if action_noise_std > 0 and reference != "feedback":
        raise ValueError("Action exploration requires --reference feedback")
    validate_rollout_options(rollout_checkpoint, reference_fraction, reference=reference)
    if reset_position_noise_m is None:
        reset_position_noise_m = 0.0007 if stage == "approach" else 0.0003
    config = SutureSceneConfig(device=device, seed=seed, reset_position_noise_m=reset_position_noise_m)
    evidence = validate_gate(gate, num_envs=num_envs, config=config, device=device)
    rollout = (
        FrozenStateRollout(rollout_checkpoint, stage=stage, evidence=evidence, reference_fraction=reference_fraction)
        if rollout_checkpoint is not None
        else None
    )
    max_steps = int(np.ceil(episode_seconds / config.frame_dt))
    columns = {name: [] for name in ARRAY_FIELDS if name != "returns"}
    outcomes = []
    episode_counts = np.zeros(num_envs, dtype=np.int64)
    steps = np.zeros(num_envs, dtype=np.int64)
    previous_actions = np.zeros((num_envs, 6), dtype=np.float32)
    noise_rng = np.random.default_rng(seed)
    started = time.perf_counter()
    vector_steps = collected_transitions = 0
    path = Path(path)
    task_sources = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in (
            "curriculum.py",
            "clearance.py",
            "reference.py",
            "pretrain.py",
            "terminal_evidence.py",
            *(("feedback_reference.py",) if reference == "feedback" else ()),
            *(("reference_rollout.py", "observations.py", "checkpoints.py") if rollout is not None else ()),
        )
    }
    with ParallelSutureScenes(config, num_envs=num_envs, log_dir=path.parent / "reference_workers") as scenes:
        observations = scenes.observe()
        geometry = scenes.geometry()
        task = TaskProgress(num_envs, stage=stage, geometry=geometry)
        controller_type = {"clock": ReferenceController, "feedback": FeedbackReferenceController}[reference]
        controller = controller_type(geometry, config, stage=stage)
        while np.any(episode_counts < episodes_per_env):
            active = episode_counts < episodes_per_env
            states = task.features(observations, previous_actions)
            actions = np.zeros((num_envs, 6), dtype=np.float32)
            actions[active] = controller([observations[index] for index in np.flatnonzero(active)])
            if not np.isfinite(states[active]).all() or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1):
                raise ValueError("Physical reference produced invalid observations or commands")
            if rollout is None:
                executed = exploration_actions(actions, noise_std=action_noise_std, rng=noise_rng)
            else:
                policy_means = np.zeros_like(actions)
                policy_means[active] = rollout(states[active])
                executed = rollout_commands(
                    actions,
                    policy_means,
                    reference_fraction=reference_fraction,
                    noise_std=action_noise_std,
                    rng=noise_rng,
                )
            executed[~active] = 0
            observations = scenes.step(executed)
            rewards, terminated, metrics = task.update(observations, executed)
            steps[active] += 1
            timeouts = (steps >= max_steps) & ~terminated
            done = (terminated | timeouts) & active
            for index in np.flatnonzero(active):
                episode_id = int(index * episodes_per_env + episode_counts[index])
                columns["states"].append(states[index].copy())
                columns["actions"].append(actions[index].copy())
                columns["executed_actions"].append(executed[index].copy())
                columns["rewards"].append(float(rewards[index]))
                columns["dones"].append(bool(done[index]))
                columns["episode_ids"].append(episode_id)
                columns["env_ids"].append(int(index))
                columns["steps"].append(int(steps[index] - 1))
                if done[index]:
                    diagnostics = observations[index]["diagnostics"]
                    outcomes.append(
                        {
                            "episode_id": episode_id,
                            "env_id": int(index),
                            "steps": int(steps[index]),
                            "success": bool(metrics["success"][index]),
                            "failure": bool(metrics["failure"][index]),
                            "timeout": bool(timeouts[index]),
                            "physical_time_s": diagnostics["physical_time_s"],
                            "interaction_events": diagnostics.get("interaction_events", []),
                            "failure_reason": diagnostics.get("failure_reason"),
                            "terminal_evidence": terminal_evidence(observations[index], metrics, index),
                        }
                    )
            vector_steps += 1
            collected_transitions += int(active.sum())
            if vector_steps % 60 == 0 or done.any():
                print(
                    json.dumps(
                        {
                            "collection_progress": {
                                "vector_steps": vector_steps,
                                "transitions": collected_transitions,
                                "completed_episodes": len(outcomes),
                                "successful_episodes": sum(item["success"] for item in outcomes),
                                "target_episodes": num_envs * episodes_per_env,
                                "wall_seconds": time.perf_counter() - started,
                            }
                        }
                    ),
                    flush=True,
                )
            previous_actions[:] = executed
            episode_counts[done] += 1
            ids = np.flatnonzero(done & (episode_counts < episodes_per_env)).tolist()
            if ids:
                for index, reset in zip(ids, scenes.reset(ids), strict=True):
                    observations[index] = reset
                task.reset(ids)
                previous_actions[ids] = 0
                steps[ids] = 0
    # Refuse to bind data collected across source/configuration changes.
    validate_gate(gate, num_envs=num_envs, config=config, device=device)
    if rollout is not None:
        rollout.verify_unchanged()
    if any(
        hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest
        for name, digest in task_sources.items()
    ):
        raise ValueError("Task/reference sources changed during demonstration collection")
    arrays = {
        name: np.asarray(
            values,
            dtype=np.bool_
            if name == "dones"
            else np.int64
            if name in ("episode_ids", "env_ids", "steps")
            else np.float32,
        )
        for name, values in columns.items()
    }
    arrays["returns"] = discounted_returns(arrays["rewards"], arrays["episode_ids"], gamma)
    metadata = {
        "schema_version": DATASET_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "collection_method": "finite_servo_geometric_reference"
        if rollout is None
        else "finite_servo_feedback_state_policy_mixture",
        "physical_collection": True,
        "stage": stage,
        "num_envs": num_envs,
        "episodes_per_env": episodes_per_env,
        "episode_seconds": episode_seconds,
        "seed": seed,
        "discount": gamma,
        "return_estimator": "finite-horizon discounted rewards; zero bootstrap at terminal/time limit",
        "scaling_evidence": str(Path(gate).resolve()),
        "solver_fingerprint": evidence["solver_fingerprint"],
        "runtime_identity": evidence["runtime_identity"],
        "physical_scene_configuration": asdict(config),
        "reference": reference,
        "reference_controller": f"{controller_type.__module__}:{controller_type.__name__}",
        "reference_parameters": asdict(controller.parameters) if reference == "feedback" else None,
        "action_noise_std": action_noise_std,
        "action_noise_seed": seed if action_noise_std > 0 else None,
        "action_noise_generator": type(noise_rng.bit_generator).__name__,
        "action_noise_distribution": "independent Gaussian per world/step/axis, before componentwise clipping",
        "action_semantics": ACTION_SEMANTICS.copy(),
        "task_reference_source_sha256": task_sources,
        "task_tolerance_m": task.tolerance,
        "extraction_success_requirements": extraction_success_requirements(task.tolerance),
        "terminal_evidence_timing": "post-action at each episode outcome, before reset or subsequent physics steps; null means unavailable or nonfinite",
        "entry_position_m": np.asarray(geometry["entry_position"]).tolist(),
        "exit_position_m": np.asarray(geometry["exit_position"]).tolist(),
        "ready_pose_xyzw": np.asarray(geometry["ready_pose"]).tolist(),
        "camera_observations": False,
        "camera": None,
        "observations": "TaskProgress.features,43D, before the executed action",
        "actions": "clean bounded reference labels at the stored physical state; actor fitting targets",
        "executed_actions": "clipped noisy Cartesian servo increments actually passed to solver and task"
        if rollout is None
        else "reference/state-policy mean mixture plus seeded noise, clipped and actually passed to solver and task",
        "episodes": outcomes,
        "transitions": len(arrays["states"]),
        "demonstration_success_rate": sum(item["success"] for item in outcomes) / len(outcomes),
        "wall_seconds": time.perf_counter() - started,
        "scope": "geometric reference demonstrations; not learned-policy evaluation"
        if rollout is None
        else "feedback-labeled physical mixed-policy collection; not unassisted learned-policy evaluation",
    }
    if rollout is not None:
        metadata["rollout_mixture"] = rollout.metadata
    save_dataset(path, arrays, metadata)
    return metadata


def teacher_algorithm(
    states, *, seed=42, learning_rate=3e-4, gamma=0.995, teacher_action_history=True, initial_action_std=0.2
):
    """Construct the actual configured PPO models/storage/optimizer on CPU."""
    import torch
    from rsl_rl.storage import RolloutStorage
    from rsl_rl.utils import resolve_class
    from tensordict import TensorDict

    from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config

    if not np.isfinite(initial_action_std) or not 0.05 <= initial_action_std <= 0.3:
        raise ValueError("Initial action standard deviation must lie in [0.05,0.3]")
    torch.manual_seed(seed)
    run_cfg = StatePPORunnerCfg()
    run_cfg.seed, run_cfg.device = seed, "cpu"
    run_cfg.algorithm.learning_rate = learning_rate
    run_cfg.algorithm.gamma = gamma
    run_cfg.actor.distribution_cfg.init_std = float(initial_action_std)
    cfg = runner_config(run_cfg)
    values = torch.as_tensor(teacher_states(states, action_history=teacher_action_history), dtype=torch.float32)
    obs = TensorDict({"policy": values, "critic": values}, batch_size=[len(values)])
    actor_class, actor_kwargs = resolve_class(cfg["actor"])
    critic_class, critic_kwargs = resolve_class(cfg["critic"])
    actor = actor_class(obs, cfg["obs_groups"], "actor", 6, **actor_kwargs)
    critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_kwargs)
    storage = RolloutStorage("rl", 1, 1, obs[:1], [6], "cpu")
    algorithm_class, algorithm_kwargs = resolve_class(cfg["algorithm"])
    algorithm_kwargs.pop("share_cnn_encoders", None)
    algorithm = algorithm_class(actor, critic, storage, device="cpu", **algorithm_kwargs)
    return algorithm, obs, cfg


def initial_action_weights(steps, *, initial_steps=30, initial_weight=1.0):
    """Weight actual early-episode labels without changing data or critic targets."""
    if type(initial_steps) is not int or initial_steps < 0:
        raise ValueError("Initial step count must be a nonnegative integer")
    if not np.isfinite(initial_weight) or initial_weight <= 0 or initial_weight > float(np.finfo(np.float32).max):
        raise ValueError("Initial action weight must be positive, finite and representable as float32")
    steps = np.asarray(steps)
    if steps.ndim != 1 or steps.dtype.kind not in "iu" or np.any(steps < 0):
        raise ValueError("Episode steps must be a vector of nonnegative integers")
    weights = np.where(steps < initial_steps, initial_weight, 1.0).astype(np.float32)
    if np.any(weights <= 0):
        raise ValueError("Initial action weight must be representable as positive float32")
    return weights


def weighted_action_mse(prediction, labels, weights):
    """Mean six-axis squared error, normalized by the transition weights' sum."""
    per_transition = (prediction - labels).square().mean(dim=-1)
    return (per_transition * weights).sum() / weights.sum()


def _action_mse_metrics(prediction, labels, weights, initial_mask):
    import torch

    per_transition = (prediction - labels).square().mean(dim=-1)
    return {
        "action_mse": float(torch.nn.functional.mse_loss(prediction, labels)),
        "weighted_action_mse": float(weighted_action_mse(prediction, labels, weights)),
        "initial_action_mse": float(per_transition[initial_mask].mean()) if initial_mask.any() else None,
        "remaining_action_mse": float(per_transition[~initial_mask].mean()) if (~initial_mask).any() else None,
    }


def fit_teacher(
    dataset,
    output,
    *,
    epochs=100,
    batch_size=256,
    seed=42,
    learning_rate=3e-4,
    fit_critic=True,
    mask_action_history=False,
    initial_steps=30,
    initial_weight=1.0,
    velocity_dropout_probability=0.0,
    initial_action_std=0.2,
):
    """Fit bounded reference labels, then save a genuine PPO-compatible checkpoint."""
    output = prepare_output_directory(output)
    import torch

    from isaaclab_suturebot.augmentation import actor_velocity_dropout, validate_velocity_dropout

    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Fitting requires positive epochs, batch size and learning rate")
    if type(mask_action_history) is not bool:
        raise ValueError("mask_action_history must be boolean")
    arrays, provenance = load_dataset(dataset)
    from isaaclab_suturebot.control import control_contract, require_free_needle

    for physical in (
        provenance.get("physical_scene_configuration") or {},
        (provenance.get("runtime_identity") or {}).get("physical_configuration", {}),
    ):
        require_free_needle(physical.get("control_mode", "free_needle"), operation="Reference behavior cloning")
    validate_velocity_dropout(velocity_dropout_probability, provenance=provenance)
    weights = torch.as_tensor(
        initial_action_weights(arrays["steps"], initial_steps=initial_steps, initial_weight=initial_weight)
    )
    initial_mask = torch.as_tensor(arrays["steps"] < initial_steps)
    algorithm, obs, configuration = teacher_algorithm(
        arrays["states"],
        seed=seed,
        learning_rate=learning_rate,
        gamma=provenance["discount"],
        teacher_action_history=not mask_action_history,
        initial_action_std=initial_action_std,
    )
    algorithm.actor.update_normalization(obs)
    algorithm.critic.update_normalization(obs)
    labels = torch.as_tensor(arrays["actions"])
    returns = torch.as_tensor(arrays["returns"]).unsqueeze(-1)
    generator = torch.Generator().manual_seed(seed)
    augmentation_generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        before = _action_mse_metrics(algorithm.actor(obs), labels, weights, initial_mask)
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        total_action_loss = total_weighted_action_loss = total_value_loss = 0.0
        for indices in torch.randperm(len(labels), generator=generator).split(batch_size):
            actor_observations = actor_velocity_dropout(
                obs[indices], velocity_dropout_probability, generator=augmentation_generator
            )
            prediction = algorithm.actor(actor_observations)
            ordinary_actor_loss = torch.nn.functional.mse_loss(prediction, labels[indices])
            actor_loss = (
                ordinary_actor_loss
                if initial_weight == 1.0 or initial_steps == 0
                else weighted_action_mse(prediction, labels[indices], weights[indices])
            )
            critic_loss = (
                torch.nn.functional.mse_loss(algorithm.critic(obs[indices]), returns[indices])
                if fit_critic
                else actor_loss.new_zeros(())
            )
            if not torch.isfinite(actor_loss + critic_loss):
                raise ValueError("Behavior cloning produced nonfinite loss")
            algorithm.optimizer.zero_grad()
            (actor_loss + critic_loss).backward()
            torch.nn.utils.clip_grad_norm_(
                list(algorithm.actor.parameters()) + list(algorithm.critic.parameters()), 1.0
            )
            algorithm.optimizer.step()
            total_action_loss += float(ordinary_actor_loss.detach()) * len(indices)
            total_weighted_action_loss += float(actor_loss.detach()) * float(weights[indices].sum())
            total_value_loss += float(critic_loss.detach()) * len(indices)
        history.append(
            {
                "epoch": epoch + 1,
                "action_mse": total_action_loss / len(labels),
                "weighted_action_mse": total_weighted_action_loss / float(weights.sum()),
                "return_mse": total_value_loss / len(labels),
            }
        )
    with torch.no_grad():
        after = _action_mse_metrics(algorithm.actor(obs), labels, weights, initial_mask)
    with Path(dataset).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "mode": "teacher",
        "stage": provenance["stage"],
        "seed": seed,
        "num_envs": provenance.get("num_envs"),
        "camera": None,
        "camera_source": None,
        "training_method": "geometric_reference_behavior_cloning",
        "control_mode": "free_needle",
        "control_contract": control_contract("free_needle"),
        "ppo_updates": 0,
        "training_completed": True,
        "behavior_cloning_epochs": epochs,
        "fit_critic": fit_critic,
        "teacher_action_history": not mask_action_history,
        "initial_steps": initial_steps,
        "initial_weight": float(initial_weight),
        "initial_transition_count": int(initial_mask.sum()),
        "remaining_transition_count": int((~initial_mask).sum()),
        "actor_loss_weighting": "per-transition weight for steps < initial_steps, normalized by batch weight sum",
        "velocity_dropout_probability": float(velocity_dropout_probability),
        "initial_action_std": float(initial_action_std),
        "actor_observation_augmentation": {
            "kind": "velocity_dropout",
            "probability": float(velocity_dropout_probability),
            "raw_state_columns": list(range(7, 13)),
            "seed": seed if velocity_dropout_probability else None,
            "scope": "synthetic actor observations with feedback labels; not physical transitions",
            "critic_observations": "unaltered recorded observations after checkpoint observation mask",
        },
        "iterations_completed_this_run": 0,
        "iteration_start": 0,
        "iteration_end": 0,
        "solver_fingerprint": provenance["solver_fingerprint"],
        "runtime_identity": provenance["runtime_identity"],
        "scaling_evidence": provenance.get("scaling_evidence"),
        "demonstration_provenance": provenance,
        "dataset": str(Path(dataset).resolve()),
        "dataset_sha256": digest,
        "fitting_source_sha256": {
            name: hashlib.sha256(Path(__file__).parent.joinpath(name).read_bytes()).hexdigest()
            for name in ("pretrain.py", "tasks/agents.py", "augmentation.py")
        },
        "runner_configuration": configuration,
        "dataset_transitions": len(labels),
        "behavior_cloning_label_array": "actions",
        "behavior_cloning_label_semantics": "clean_reference_labels"
        if provenance["schema_version"] == 2
        else "legacy_noiseless_reference_and_executed_actions",
        "environment_configuration": {
            "teacher_action_history": not mask_action_history,
            "backend": "ParallelSutureScenes",
            "stage": provenance["stage"],
            "physical_scene_configuration": provenance.get("physical_scene_configuration"),
            "task_tolerance_m": provenance.get("task_tolerance_m"),
            "task_reference_source_sha256": provenance.get("task_reference_source_sha256"),
        },
        **{f"bc_{name}_before": value for name, value in before.items()},
        **{f"bc_{name}_after": value for name, value in after.items()},
        "bc_metric_observations": "recorded states after checkpoint observation mask, without fitting augmentation",
        "loss_history_observations": "actor fitting observations, including any requested velocity dropout",
        "loss_history": history,
        "evaluation_success_rate": None,
        "wall_seconds": time.perf_counter() - started,
        "scope": "reference-informed initialization only; no PPO updates or learned-policy success claim",
    }
    prepare_output_directory(output)
    # PPO.save supplies genuine actor/critic/optimizer state. The runner adds
    # only its conventional iteration/infos fields, reproduced here at zero.
    payload = algorithm.save()
    payload.update(iter=0, infos=metadata)
    encoded = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()
    with _new_artifact_pair(output / "model_final.pt", output / "run.json") as (stream, metadata_stream):
        torch.save(payload, stream)
        metadata_stream.write(encoded)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=STAGES, default="exit", help="Collection stage; fitting uses the dataset's stage"
    )
    parser.add_argument("--dataset", type=Path, default=Path("outputs/reference_exit.npz"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--episodes-per-env", type=int, default=4)
    parser.add_argument("--episode-seconds", type=float, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference", choices=("clock", "feedback"), default="clock")
    parser.add_argument(
        "--rollout-checkpoint",
        type=Path,
        help="Optional validated state teacher for feedback-labeled physical collection",
    )
    parser.add_argument(
        "--reference-fraction",
        type=float,
        help="Explicit reference contribution in [0,1]; requires --rollout-checkpoint and --reference feedback",
    )
    parser.add_argument(
        "--action-noise-std",
        type=float,
        default=0.0,
        help="Gaussian exploration standard deviation in normalized action units; nonzero requires feedback",
    )
    parser.add_argument(
        "--reset-position-noise",
        type=float,
        default=None,
        help="Reset perturbation in metres; default 0.7 mm approach, 0.3 mm contact stages",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--initial-steps", type=int, default=30, help="Weight actor labels below this episode step")
    parser.add_argument(
        "--initial-weight", type=float, default=1.0, help="Positive early-episode actor loss weight; 1 is unchanged"
    )
    parser.add_argument(
        "--velocity-dropout-probability",
        type=float,
        default=0.0,
        help="Actor-only dropout of raw velocity columns 7:13; nonzero requires feedback demonstrations",
    )
    parser.add_argument(
        "--initial-action-std",
        type=float,
        default=0.2,
        help="Initial stochastic PPO action standard deviation in [0.05,0.3]; deterministic fitting is unchanged",
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-critic-fit", action="store_true")
    parser.add_argument(
        "--mask-action-history",
        action="store_true",
        help="Zero teacher state slots 30:36 before actor/critic normalization and fitting; preserve the 43D layout.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect-only", action="store_true")
    mode.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    validate_rollout_options(
        args.rollout_checkpoint, args.reference_fraction, reference=args.reference, fit_only=args.fit_only
    )
    if args.rollout_checkpoint is not None:
        import torch

        if args.cpu_threads < 1:
            raise ValueError("CPU thread count must be positive")
        torch.set_num_threads(args.cpu_threads)
    # In combined collection/fitting mode, reject an occupied fit destination
    # before spending time generating a new physical dataset.
    if not args.collect_only and (args.output is not None or not args.fit_only):
        prepare_output_directory(args.output or Path("logs") / f"reference_bc_{args.stage}")
    if not args.fit_only:
        metadata = collect_reference(
            args.dataset,
            gate=args.gate,
            stage=args.stage,
            num_envs=args.num_envs,
            episodes_per_env=args.episodes_per_env,
            episode_seconds=args.episode_seconds,
            device=args.device,
            seed=args.seed,
            reset_position_noise_m=args.reset_position_noise,
            reference=args.reference,
            action_noise_std=args.action_noise_std,
            rollout_checkpoint=args.rollout_checkpoint,
            reference_fraction=args.reference_fraction,
        )
        print(
            json.dumps({"dataset": str(args.dataset), "reference_success_rate": metadata["demonstration_success_rate"]})
        )
    if not args.collect_only:
        import torch

        if args.cpu_threads < 1:
            raise SystemExit("CPU thread count must be positive")
        torch.set_num_threads(args.cpu_threads)
        _, data_metadata = load_dataset(args.dataset)
        output = args.output or Path("logs") / f"reference_bc_{data_metadata['stage']}"
        metadata = fit_teacher(
            args.dataset,
            output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            learning_rate=args.learning_rate,
            fit_critic=not args.no_critic_fit,
            mask_action_history=args.mask_action_history,
            initial_steps=args.initial_steps,
            initial_weight=args.initial_weight,
            velocity_dropout_probability=args.velocity_dropout_probability,
            initial_action_std=args.initial_action_std,
        )
        print(
            json.dumps(
                {
                    "checkpoint": str(output / "model_final.pt"),
                    "training_method": metadata["training_method"],
                    "action_mse": metadata["bc_action_mse_after"],
                }
            )
        )


if __name__ == "__main__":
    main()
