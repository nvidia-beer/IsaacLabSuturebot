"""CPU audit of a learned exit trace against its physical feedback demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from isaaclab_suturebot.feedback_reference import FeedbackReferenceController


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_dataset_lineage(metadata):
    """Find one consistent fitted-dataset identity through checkpoint ancestry.

    PPO run metadata nests its initializer under ``source_checkpoint_metadata``.
    Inspect every ancestor instead of silently trusting the first dataset hash.
    """
    identities = {}
    visited = set()
    path = ["checkpoint_metadata"]
    while metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("Checkpoint dataset lineage must contain metadata dictionaries")
        if id(metadata) in visited:
            raise ValueError("Checkpoint dataset lineage contains a cycle")
        visited.add(id(metadata))
        if "dataset_sha256" in metadata:
            value = metadata["dataset_sha256"]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Checkpoint dataset lineage contains an invalid SHA-256")
            identities.setdefault(value, []).append(path.copy())
        metadata = metadata.get("source_checkpoint_metadata")
        path.append("source_checkpoint_metadata")
    if not identities:
        raise ValueError("Trace checkpoint has no recorded fitted-dataset lineage")
    if len(identities) != 1:
        raise ValueError("Checkpoint dataset lineage contains conflicting dataset identities")
    value, paths = next(iter(identities.items()))
    return {"sha256": value, "metadata_paths": paths}


def summary(values):
    values = np.asarray(values)
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--feedback-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in archive.files}
    with np.load(args.dataset, allow_pickle=False) as archive:
        dataset = {key: archive[key] for key in archive.files}
    trace_metadata = json.loads(str(trace.pop("metadata_json")))
    provenance = json.loads(str(dataset.pop("metadata")))
    physical_report = json.loads(args.feedback_report.read_text())
    evaluation = trace_metadata["evaluation"]
    if evaluation["stage"] != "exit" or provenance["stage"] != "exit":
        raise ValueError("This diagnostic currently supports the entry/exit primitive")
    dataset_lineage = resolve_dataset_lineage(evaluation["checkpoint_metadata"])
    if dataset_lineage["sha256"] != digest(args.dataset):
        raise ValueError("Trace checkpoint initializer was fitted from a different dataset")
    entry = np.asarray(provenance["entry_position_m"])
    geometry = {"insertion_plan": physical_report["insertion_plan"], "ready_pose": provenance["ready_pose_xyzw"]}
    controller = FeedbackReferenceController(geometry, SimpleNamespace(**provenance["physical_scene_configuration"]))
    selected = trace["first_episode_mask"]

    def measures(poses, targets):
        flat_pose, flat_target = poses.reshape(-1, 7), targets.reshape(-1, 7)
        observations = [
            {"needle_pose": pose, "target_pose": target} for pose, target in zip(flat_pose, flat_target, strict=True)
        ]
        decisions = [controller.decision(item) for item in observations]
        metrics = {
            key: np.asarray([item[key] for item in decisions]).reshape(poses.shape[:-1])
            for key in (
                "measured_phase_rad",
                "position_error_m",
                "orientation_error_rad",
                "servo_position_lag_m",
                "servo_orientation_lag_rad",
                "recovery_gate",
                "servo_lag_gate",
            )
        }
        metrics["arc_progress_m"] = (metrics.pop("measured_phase_rad") - controller.initial_angle) * controller.radius
        return metrics, controller(observations).reshape(*poses.shape[:-1], 6)

    learned, labels = measures(trace["needle_pose"], trace["target_pose"])
    states = dataset["states"]
    demo_poses = np.c_[entry + states[:, :3] * 0.01, states[:, 3:7]]
    demo_targets = np.c_[entry + states[:, 19:22] * 0.01, states[:, 22:26]]
    demo, _ = measures(demo_poses, demo_targets)
    axis = np.asarray(controller.plan["axis"])
    learned["projected_angular_action"] = trace["executed_actions"][:, :, 3:] @ axis
    demo["projected_angular_action"] = dataset["executed_actions"][:, 3:] @ axis
    learned["feedback_action_rmse"] = np.sqrt(np.square(trace["executed_actions"] - labels).mean(axis=-1))
    differences = np.diff(learned["arc_progress_m"], axis=0)
    valid_differences = selected[1:] & selected[:-1]
    step_count = len(selected)
    waveform = {"control_step_before_action": list(range(step_count))}
    for key, values in learned.items():
        waveform[f"learned_mean_{key}"] = [
            float(values[step, selected[step]].mean()) if selected[step].any() else None for step in range(step_count)
        ]
        if key in demo:
            waveform[f"demonstrations_mean_{key}"] = [
                float(demo[key][dataset["steps"] == step].mean()) if np.any(dataset["steps"] == step) else None
                for step in range(step_count)
            ]
    report = {
        "schema_version": 1,
        "scope": "Measured physical learned-policy trace; geometric feedback evaluated offline only for error comparison. Canonical fixed-pair trial, not randomized-start generalization.",
        "trace_sha256": digest(args.trace),
        "dataset_sha256": digest(args.dataset),
        "dataset_lineage": dataset_lineage,
        "analysis_script_sha256": digest(__file__),
        "checkpoint_sha256": trace_metadata["checkpoint_sha256"],
        "feedback_geometry_report_sha256": digest(args.feedback_report),
        "trace_convention": "Observations are pre-action; task metrics/dones are post-step. Final physical terminal pose is not included.",
        "physical_transition_count": int(selected.sum()),
        "unique_initial_positions": int(np.unique(trace["needle_pose"][0, :, :3], axis=0).shape[0]),
        "successes": int(sum(item["success"] for item in evaluation["episodes"])),
        "entry_steps_one_based": [
            int(np.flatnonzero(trace["task_valid_entry"][:, world] & selected[:, world])[0] + 1)
            for world in range(selected.shape[1])
        ],
        "exit_steps_one_based": [
            int(np.flatnonzero(trace["task_valid_exit"][:, world] & selected[:, world])[0] + 1)
            for world in range(selected.shape[1])
        ],
        "measured_backward_arc_increments": int((differences[valid_differences] < -1e-8).sum()),
        "measured_arc_increment_m": summary(differences[valid_differences]),
        "learned_physical_metrics": {key: summary(values[selected]) for key, values in learned.items()},
        "demonstration_physical_metrics": {key: summary(values) for key, values in demo.items()},
        "executed_action_max_absolute": float(np.abs(trace["executed_actions"][selected]).max()),
        "waveform": waveform,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
        for ax, (key, scale, label) in zip(
            axes.flat,
            (
                ("arc_progress_m", 1e3, "Measured arc progress (mm)"),
                ("projected_angular_action", 1, "Angular action along arc (normalized)"),
                ("position_error_m", 1e6, "Off-arc pose error (µm)"),
                ("orientation_error_rad", 1e3, "Off-arc orientation error (mrad)"),
            ),
            strict=True,
        ):
            for prefix, name in (
                ("learned", "Learned policy, physical scenes"),
                ("demonstrations", "Feedback demos, noisy actions"),
            ):
                ax.plot(
                    waveform["control_step_before_action"],
                    np.asarray(waveform[f"{prefix}_mean_{key}"]) * scale,
                    label=name,
                )
            ax.set(xlabel="Control step before action", ylabel=label)
            ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=8)
        figure.suptitle("Canonical entry/exit: learned policy vs physical demonstrations")
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.plot, dpi=160)
        plt.close(figure)
    print(json.dumps({key: value for key, value in report.items() if key != "waveform"}, indent=2))


if __name__ == "__main__":
    main()
