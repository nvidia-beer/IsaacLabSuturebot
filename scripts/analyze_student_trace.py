"""CPU diagnosis of first-episode student motion; no policy or physics execution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def orientation_projection(poses, plan):
    """Unwrap measured orientation; do not clip backward/off-path motion to zero."""
    rotation = Rotation.from_quat(poses[:, 3:])
    radial = rotation.apply(np.broadcast_to(np.asarray(plan["local_basis"])[:, 0], (len(poses), 3)))
    projection = np.c_[radial @ plan["radial"], radial @ plan["tangent"]]
    if np.min(np.linalg.norm(projection, axis=1)) < 1e-6:
        raise ValueError("Orientation projection is degenerate; no meaningful phase can be reported")
    phase = np.unwrap(np.arctan2(projection[:, 1], projection[:, 0]))
    phase += 2 * np.pi * np.round((plan["initial_angle"] - phase[0]) / (2 * np.pi))
    return phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--geometry-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluation = json.loads(args.evaluation.read_text())
    geometry = json.loads(args.geometry_report.read_text())
    with np.load(args.trace, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(data.pop("metadata_json")))
    if evaluation["controller"] != "student" or evaluation["trace"]["sha256"] != digest(args.trace):
        raise ValueError("Expected an identified student evaluation trace")
    checkpoint = evaluation["checkpoint_metadata"]["validated_checkpoint_sha256"]
    if metadata["checkpoint_sha256"] != checkpoint:
        raise ValueError("Trace and evaluation name different checkpoints")
    if geometry["runtime_identity"]["assets"] != evaluation["runtime_identity"]["assets"]:
        raise ValueError("Geometry plan must refer to the same physical assets")
    physical = evaluation["runtime_identity"]["physical_configuration"]
    for key in ("region", "entry_xy", "exit_xy", "translation_step", "rotation_step", "frame_dt"):
        if physical[key] != geometry["physical_scene_configuration"][key]:
            raise ValueError(f"Geometry report differs in physical field {key}")
    plan = geometry["insertion_plan"]
    entry = np.asarray(geometry["entry_position_m"])
    records, waveform = [], []
    for world, outcome in enumerate(evaluation["episodes"]):
        indices = np.flatnonzero(data["first_episode_mask"][:, world])
        if not np.array_equal(indices, np.arange(len(indices))) or outcome["steps"] != len(indices):
            raise ValueError("Every first episode must be a complete prefix through its terminal transition")
        pose, target, actions, tip, times = (
            data[key][indices, world]
            for key in ("needle_pose", "target_pose", "executed_actions", "tip_position", "physical_time_s")
        )
        if not all(np.isfinite(item).all() for item in (pose, target, actions, tip, times)):
            raise ValueError("Motion diagnosis requires finite accepted state and actions")
        if np.any(np.diff(times) <= 0) or np.any(np.abs(actions) > 1):
            raise ValueError("Trace timestamps must increase and executed actions must remain bounded")
        phase = orientation_projection(pose, plan)
        commanded_phase = orientation_projection(target, plan)
        displacement = pose[:, :3] - pose[0, :3]
        command_displacement = target[:, :3] - target[0, :3]
        expected_displacement = np.vstack((np.zeros((1, 3)), np.cumsum(actions[:-1, :3], axis=0, dtype=float)))
        expected_displacement *= physical["translation_step"]
        lag = np.linalg.norm(target[:, :3] - pose[:, :3], axis=1)
        distances = np.linalg.norm(tip - entry, axis=1)
        delta_q = Rotation.from_quat(pose[1:, 3:]) * Rotation.from_quat(pose[:-1, 3:]).inv()
        record = {
            "world": world,
            "outcome": outcome,
            "first_pre_action_needle_pose_xyzw": pose[0].tolist(),
            "last_pre_action_needle_pose_xyzw": pose[-1].tolist(),
            "first_pre_action_target_pose_xyzw": target[0].tolist(),
            "last_pre_action_target_pose_xyzw": target[-1].tolist(),
            "first_tip_position_m": tip[0].tolist(),
            "last_tip_position_m": tip[-1].tolist(),
            "last_pre_action_time_s": float(times[-1]),
            "needle_net_translation_m": float(np.linalg.norm(displacement[-1])),
            "needle_sampled_translation_path_length_m": float(
                np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1).sum()
            ),
            "needle_sampled_angular_path_length_rad": float(delta_q.magnitude().sum()),
            "needle_unwrapped_orientation_projection_change_rad": float(phase[-1] - phase[0]),
            "target_unwrapped_orientation_projection_change_rad": float(commanded_phase[-1] - commanded_phase[0]),
            "maximum_position_servo_lag_m": float(lag.max()),
            "last_position_servo_lag_m": float(lag[-1]),
            "command_translation_action_reconstruction_max_error_m": float(
                np.linalg.norm(command_displacement - expected_displacement, axis=1).max()
            ),
            "minimum_tip_distance_to_entry_m": float(distances.min()),
            "last_tip_distance_to_entry_m": float(distances[-1]),
            "unique_executed_action_vectors": int(len(np.unique(actions, axis=0))),
            "first_executed_action": actions[0].tolist(),
            "last_executed_action": actions[-1].tolist(),
            "action_component_minimum": actions.min(axis=0).tolist(),
            "action_component_maximum": actions.max(axis=0).tolist(),
            "saturated_action_component_fraction": float(np.mean(np.abs(actions) >= 1)),
            "valid_entry_recorded": bool(data["task_valid_entry"][indices, world].any()),
            "valid_exit_recorded": bool(data["task_valid_exit"][indices, world].any()),
            "task_failure_recorded": bool(data["task_failure"][indices, world].any()),
        }
        records.append(record)
        if world == 0:
            for step in sorted({0, 30, 60, 120, 240, 480, len(indices) - 1} & set(indices)):
                waveform.append(
                    {
                        "step_before_action": int(step),
                        "time_s": float(times[step]),
                        "needle_translation_from_start_m": displacement[step].tolist(),
                        "target_translation_from_start_m": command_displacement[step].tolist(),
                        "orientation_projection_change_rad": float(phase[step] - phase[0]),
                        "tip_position_m": tip[step].tolist(),
                        "executed_action": actions[step].tolist(),
                    }
                )
    result = {
        "schema_version": 1,
        "scope": "CPU audit of saved first-episode actual student motion; no physical simulation or new policy evaluation",
        "analysis_script_sha256": digest(__file__),
        "evaluation_sha256": digest(args.evaluation),
        "trace_sha256": digest(args.trace),
        "geometry_report_sha256": digest(args.geometry_report),
        "checkpoint_sha256": checkpoint,
        "physical_transitions": int(data["first_episode_mask"].sum()),
        "worlds": records,
        "world_zero_checkpoints": waveform,
        "orientation_projection_scope": "Unwrapped orientation around the reference plane; large off-path motion means this is NOT distance travelled along the intended needle arc",
        "planned_entry_phase_change_rad": float(-plan["initial_angle"]),
        "planned_exit_phase_change_rad": float(plan["exit_angle"] - plan["initial_angle"]),
        "timing": "State is pre-action; outcomes are post-step. The final post-action terminal pose is absent.",
        "causal_limit": "These traces identify executed motion and constant output, not the cause inside the image encoder, optimizer or observation pipeline",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"world_zero": records[0], "physical_transitions": result["physical_transitions"]}, indent=2))


if __name__ == "__main__":
    main()
