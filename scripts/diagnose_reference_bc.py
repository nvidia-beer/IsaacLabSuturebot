"""CPU-only BC conditioning diagnostics; synthetic probes are not physics rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tensordict import TensorDict

from isaaclab_suturebot.curriculum import TaskProgress
from isaaclab_suturebot.feedback_reference import FeedbackReferenceController
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.pretrain import load_dataset, teacher_algorithm
from isaaclab_suturebot.reference import pose_at


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feedback-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--find-fixed-point", action="store_true", help="Also search for a synthetic zero-action pose")
    args = parser.parse_args()
    torch.set_num_threads(1)
    arrays, metadata = load_dataset(args.dataset)
    physical_report = json.loads(args.feedback_report.read_text())
    geometry = {"insertion_plan": physical_report["insertion_plan"]}
    for key, value in geometry["insertion_plan"].items():
        if isinstance(value, list):
            geometry["insertion_plan"][key] = np.asarray(value)
    geometry["ready_pose"] = np.asarray(metadata["ready_pose_xyzw"])
    geometry["entry_position"] = np.asarray(metadata["entry_position_m"])
    geometry["exit_position"] = np.asarray(metadata["exit_position_m"])
    config = SimpleNamespace(**metadata["physical_scene_configuration"])
    controller = FeedbackReferenceController(geometry, config, "exit")
    task = TaskProgress(1, stage="exit", geometry=geometry)
    initial = arrays["states"][arrays["steps"] == 0]
    local_tips = [Rotation.from_quat(row[3:7]).inv().apply((row[13:16] - row[:3]) * 0.01) for row in initial]
    local_tip = np.mean(local_tips, axis=0)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    from isaaclab_suturebot.checkpoints import checkpoint_metadata, teacher_action_history_contract

    action_history = teacher_action_history_contract(checkpoint_metadata(args.checkpoint))
    algorithm, real_obs, _ = teacher_algorithm(arrays["states"], teacher_action_history=action_history)
    algorithm.load(payload, None, strict=True)
    algorithm.actor.eval()

    def predict(states):
        value = torch.tensor(teacher_states(np.asarray(states), action_history=action_history))
        with torch.inference_mode():
            return algorithm.actor(TensorDict({"policy": value, "critic": value}, batch_size=[len(value)])).numpy()

    def observation(pose, commanded=None):
        return {
            "needle_pose": pose.copy(),
            "target_pose": pose.copy() if commanded is None else commanded.copy(),
            "needle_velocity": np.zeros(6),
            "tip_position": pose[:3] + Rotation.from_quat(pose[3:]).apply(local_tip),
            "entry_position": geometry["entry_position"],
            "exit_position": geometry["exit_position"],
            "diagnostics": {"current_deformation_m": 0, "maximum_interface_force_N": 0, "engaged_track_length_m": 0},
        }

    def state(item):
        return task.features([item], np.zeros((1, 6)))[0]

    ready = geometry["ready_pose"]
    canonical = state(observation(ready))
    prediction = predict([canonical])[0]
    clean = controller([observation(ready)])[0]
    axis = geometry["insertion_plan"]["axis"]
    scale = np.array([config.translation_step] * 3 + [config.rotation_step] * 3)

    def pose_delta(delta):
        delta = np.asarray(delta) * scale
        return np.r_[ready[:3] + delta[:3], (Rotation.from_rotvec(delta[3:]) * Rotation.from_quat(ready[3:])).as_quat()]

    def action_at(delta):
        return predict([state(observation(pose_delta(delta)))])[0].astype(float)

    def jacobian(delta):
        epsilon = 0.001
        return np.column_stack(
            [
                (action_at(delta + epsilon * vector) - action_at(delta - epsilon * vector)) / (2 * epsilon)
                for vector in np.eye(6)
            ]
        )

    fixed_point_report = None
    if args.find_fixed_point:
        fixed_point = least_squares(
            action_at, np.zeros(6), jac=jacobian, max_nfev=300, ftol=1e-10, xtol=1e-10, gtol=1e-10
        )
        root_pose = pose_delta(fixed_point.x)
        root_state = state(observation(root_pose))
        root_eigenvalues = np.linalg.eigvals(np.eye(6) + jacobian(fixed_point.x))
        fixed_point_report = {
            "solver_converged": bool(fixed_point.success),
            "action_norm": float(np.linalg.norm(action_at(fixed_point.x))),
            "pose_displacement_si": (fixed_point.x * scale).tolist(),
            "teacher_state": root_state.tolist(),
            "tip_entry_distance_m": float(np.linalg.norm(root_state[13:16]) * 0.01),
            "model_action": action_at(fixed_point.x).tolist(),
            "feedback_action": controller([observation(root_pose)])[0].tolist(),
            "ideal_servo_local_eigenvalues": [[float(value.real), float(value.imag)] for value in root_eigenvalues],
            "ideal_servo_local_spectral_radius": float(np.max(np.abs(root_eigenvalues))),
            "caveat": "Same measured/commanded pose, zero velocity and no tissue contact; a candidate equilibrium, not physical proof",
        }
    pose_probe = []
    for source in ("both_poses", "measured_only", "commanded_only"):
        for index in range(6):
            for sign in (-1, 1):
                delta = np.eye(6)[index] * sign * (0.1 if index < 3 else 0.02)
                perturbed = pose_delta(delta)
                item = observation(
                    perturbed if source != "commanded_only" else ready,
                    perturbed if source != "measured_only" else ready,
                )
                model = predict([state(item)])[0]
                expert = controller([item])[0]
                pose_probe.append(
                    {
                        "source": source,
                        "axis": index,
                        "sign": sign,
                        "pose_delta_si": (delta * scale).tolist(),
                        "model_action_change": (model - prediction).tolist(),
                        "expert_action_change": (expert - clean).tolist(),
                        "model_action": model.tolist(),
                        "expert_action": expert.tolist(),
                    }
                )
    phase_probe = []
    for micrometres in (0, 0.05, 0.5, 1, 5, 10, 25, 50, 100, 250, 500, 750):
        angle = controller.initial_angle + micrometres * 1e-6 / controller.radius
        item = observation(pose_at(controller.plan, angle))
        model = predict([state(item)])[0]
        expert = controller([item])[0]
        phase_probe.append(
            {
                "arc_progress_um": micrometres,
                "model_phase_increment_rad": float(model[3:] @ axis * config.rotation_step),
                "expert_phase_increment_rad": float(expert[3:] @ axis * config.rotation_step),
                "model_action": model.tolist(),
                "expert_action": expert.tolist(),
            }
        )
    with torch.inference_mode():
        real_prediction = algorithm.actor(real_obs).numpy()
    velocity_probes = {}
    before_entry = arrays["states"][:, 26] == 0
    for name, columns in (
        ("original", slice(0, 0)),
        ("linear_zero", slice(7, 10)),
        ("angular_zero", slice(10, 13)),
        ("all_zero", slice(7, 13)),
    ):
        counterfactual = arrays["states"].copy()
        counterfactual[:, columns] = 0
        model = predict(counterfactual)
        phase_action = model[:, 3:] @ axis
        velocity_probes[name] = {
            "action_mse": float(np.square(model - arrays["actions"]).mean()),
            "before_entry_samples": int(before_entry.sum()),
            "before_entry_mean_projected_angular_action": float(phase_action[before_entry].mean())
            if before_entry.any()
            else None,
            "before_entry_backward_fraction": float((phase_action[before_entry] < 0).mean())
            if before_entry.any()
            else None,
        }
    groups = {}
    for name, selected in (
        ("first", arrays["steps"] == 0),
        ("steps_0_16", arrays["steps"] <= 16),
        ("later", arrays["steps"] > 16),
    ):
        error = real_prediction[selected] - arrays["actions"][selected]
        groups[name] = {
            "samples": int(selected.sum()),
            "mse": float(np.square(error).mean()),
            "rmse_percentiles": np.percentile(np.sqrt(np.square(error).mean(axis=1)), [50, 90, 99, 100]).tolist(),
        }
    normalizer = algorithm.actor.state_dict()
    std = normalizer["obs_normalizer._std"].numpy().reshape(-1)
    mean = normalizer["obs_normalizer._mean"].numpy().reshape(-1)
    normalized = (teacher_states(arrays["states"], action_history=action_history) - mean) / (std + 0.01)
    singular = np.linalg.svd(normalized - normalized.mean(axis=0), compute_uv=False)
    report = {
        "schema_version": 2,
        "scope": "CPU counterfactual conditioning; synthetic poses/zero velocities are NOT physical rollout evidence",
        "dataset_sha256": digest(args.dataset),
        "checkpoint_sha256": digest(args.checkpoint),
        "feedback_geometry_report_sha256": digest(args.feedback_report),
        "teacher_action_history": action_history,
        "canonical_state": canonical.tolist(),
        "canonical_model_action": prediction.tolist(),
        "canonical_feedback_action": clean.tolist(),
        "canonical_model_phase_increment_rad": float(prediction[3:] @ axis * config.rotation_step),
        "canonical_expert_phase_increment_rad": float(clean[3:] @ axis * config.rotation_step),
        "real_dataset_error": groups,
        "synthetic_zero_velocity_fixed_point": fixed_point_report,
        "velocity_counterfactuals_on_recorded_states": velocity_probes,
        "pose_probes": pose_probe,
        "phase_probes": phase_probe,
        "normalizer_std": std.tolist(),
        "centered_normalized_state_singular_values": singular.tolist(),
        "numeric_rank_relative_1e5": int(np.count_nonzero(singular > singular[0] * 1e-5)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "scope": report["scope"],
                "canonical_model_phase_increment_rad": report["canonical_model_phase_increment_rad"],
                "canonical_expert_phase_increment_rad": report["canonical_expert_phase_increment_rad"],
                "canonical_model_action": prediction.tolist(),
                "canonical_feedback_action": clean.tolist(),
                "initial_arc_grid": [
                    {key: value for key, value in item.items() if key.endswith("_rad") or key == "arc_progress_um"}
                    for item in phase_probe
                ],
                "command_orientation_recovery": [
                    {
                        "axis": item["axis"],
                        "sign": item["sign"],
                        "model_change": item["model_action_change"][item["axis"]],
                        "expert_change": item["expert_action_change"][item["axis"]],
                    }
                    for item in pose_probe
                    if item["source"] == "commanded_only" and item["axis"] >= 3
                ],
                "real_dataset_error": groups,
                "velocity_counterfactuals": velocity_probes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
