"""Plot recorded RSL training metrics; training outcomes are not held-out evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from datetime import UTC, datetime
from pathlib import Path

METRICS = {
    "behavior": "Loss/behavior",
    "episode_success": "Episode/success_rate",
    "collection_seconds": "Perf/collection_time",
    # The logger's namespace does not make this coefficient a loss.
    "teacher_fraction": "Loss/teacher_fraction",
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_snapshot(log_dir):
    """Parse immutable byte prefixes so appending live logs cannot change the audit."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = Path(log_dir)
    files = sorted(log_dir.glob("events.out.tfevents.*"))
    if not files:
        raise ValueError(f"No TensorBoard event files in {log_dir}")
    provenance = []
    with tempfile.TemporaryDirectory(prefix="suturebot-training-plot-") as temporary:
        for source in files:
            with source.open("rb") as stream:
                size = source.stat().st_size
                data = stream.read(size)
            if len(data) != size:
                raise ValueError(f"Event file changed by truncation while reading: {source}; rerun the plot")
            (Path(temporary) / source.name).write_bytes(data)
            provenance.append({"path": str(source.resolve()), "prefix_bytes": len(data), "prefix_sha256": digest(data)})
        accumulator = EventAccumulator(temporary, size_guidance={"scalars": 0}, purge_orphaned_data=False).Reload()
        tags = accumulator.Tags().get("scalars", [])
        records = {
            tag: [
                {"step": event.step, "value": event.value, "wall_time": event.wall_time}
                for event in accumulator.Scalars(tag)
            ]
            for tag in METRICS.values()
            if tag in tags
        }
    metadata_path = log_dir / "run.json"
    metadata, metadata_source = {}, None
    if metadata_path.exists():
        raw = metadata_path.read_bytes()
        try:
            metadata = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("run.json may be updating; rerun the plot once its write completes") from error
        if not isinstance(metadata, dict):
            raise ValueError("run.json must contain a metadata object")
        metadata_source = {"path": str(metadata_path.resolve()), "sha256": digest(raw)}
    return (
        records,
        metadata,
        {"event_prefixes": provenance, "run_metadata": metadata_source, "available_scalar_tags": tags},
    )


def build_report(records, metadata=None):
    """Align exact recorded steps; never interpolate or forward-fill outcomes."""
    metadata = metadata or {}
    selected, duplicates, invalid = {}, {}, {}
    for name, tag in METRICS.items():
        by_step = {}
        duplicate_count = 0
        for order, record in enumerate(records.get(tag, [])):
            step = int(record["step"])
            if step < 0:
                raise ValueError(f"Negative training update index for {tag}")
            rank = (float(record["wall_time"]), order)
            if step in by_step:
                duplicate_count += 1
            if step not in by_step or rank >= by_step[step][0]:
                by_step[step] = (rank, float(record["value"]))
        selected[name] = {step: value for step, (_, value) in by_step.items()}
        duplicates[name] = duplicate_count
        invalid[name] = [step for step, value in selected[name].items() if not math.isfinite(value)]
    # These are all update-indexed tags, never the logger's wall-time x axes.
    observed = sorted({step for values in selected.values() for step in values})
    if not observed:
        raise ValueError("No requested training metrics have been recorded yet")
    start = metadata.get("iteration_start", observed[0])
    if type(start) is not int or not 0 <= start <= observed[0]:
        start = observed[0]
    if observed[-1] - start > 1_000_000:
        raise ValueError("Training update span is too large for a per-update plot")
    steps = list(range(start, observed[-1] + 1))
    metrics = {}
    for name, tag in METRICS.items():
        values = selected[name]
        last = max(values) if values else None
        metrics[name] = {
            "tag": tag,
            "values": [values[step] if step in values and math.isfinite(values[step]) else None for step in steps],
            "recorded_count": len(values),
            "missing_steps": [step for step in steps if step not in values],
            "nonfinite_steps": sorted(invalid[name]),
            "duplicate_records": duplicates[name],
            "last_recorded_step": last,
            "last_recorded_value": values[last] if last is not None and math.isfinite(values[last]) else None,
        }
    fraction = metrics["teacher_fraction"]["values"]
    phases = [
        "unknown" if value is None or not 0 <= value <= 1 else "assisted" if value > 0 else "student_only"
        for value in fraction
    ]
    core_steps = set(selected["behavior"]) | set(selected["collection_seconds"])
    complete = [
        step
        for step in core_steps
        if all(
            step in selected[key] and math.isfinite(selected[key][step]) for key in ("behavior", "collection_seconds")
        )
    ]
    return {
        "schema_version": 1,
        "scope": "Recorded training diagnostics, NOT held-out or unassisted policy evaluation",
        "run": {
            key: metadata.get(key)
            for key in (
                "mode",
                "stage",
                "num_envs",
                "steps_per_env",
                "iterations_requested",
                "iteration_start",
                "training_completed",
            )
        },
        "last_logged_update_index": observed[-1],
        "observed_update_count": len(observed),
        "complete_behavior_and_collection_update_count": len(complete),
        "steps": steps,
        "metrics": metrics,
        "rollout_guidance": {
            "phase_by_step": phases,
            "assisted_recorded_updates": phases.count("assisted"),
            "student_only_recorded_updates": phases.count("student_only"),
            "unknown_updates": phases.count("unknown"),
            "coefficient_is_a_loss": False,
            "phase_source": "Only recorded Loss/teacher_fraction; no schedule extrapolation",
            "episode_caveat": "An episode reported during a student-only update may have begun during teacher assistance",
        },
        "missing_values": "null indicates no record or a nonfinite record; neither is replaced with zero or a previous value",
        "duplicate_resolution": "Latest wall_time at each tag/step wins; later record wins exact timestamp ties",
    }


def phase_spans(steps, phases):
    spans = []
    for step, phase in zip(steps, phases, strict=True):
        if spans and spans[-1][2] == phase and spans[-1][1] == step - 0.5:
            spans[-1] = (spans[-1][0], step + 0.5, phase)
        else:
            spans.append((step - 0.5, step + 0.5, phase))
    return spans


def plot_report(report, output, *, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    colors = {"assisted": "#f5ce89", "student_only": "#b4d8ec", "unknown": "#e3e3e3"}
    figure, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    steps = report["steps"]
    spans = phase_spans(steps, report["rollout_guidance"]["phase_by_step"])
    labels = {
        "behavior": "Behavior cloning loss",
        "episode_success": "Recorded episode\nsuccess rate",
        "collection_seconds": "Collection time (s)",
        "teacher_fraction": "Teacher fraction β\n(guidance coefficient)",
    }
    for axis, (key, label) in zip(axes, labels.items(), strict=True):
        for left, right, phase in spans:
            axis.axvspan(left, right, color=colors[phase], alpha=0.38, linewidth=0)
        values = np.array([float("nan") if value is None else value for value in report["metrics"][key]["values"]])
        finite = values[np.isfinite(values)]
        axis.plot(steps, values, color="#133f64", linewidth=1.3, marker="o", markersize=3)
        if not len(finite):
            axis.text(0.5, 0.5, "No metric recorded", transform=axis.transAxes, ha="center", color="#666666")
        elif key == "behavior" and np.all(finite > 0):
            axis.set_yscale("log")
        if key in ("episode_success", "teacher_fraction"):
            axis.set_ylim(
                min(-0.05, float(finite.min()) - 0.05) if len(finite) else -0.05,
                max(1.05, float(finite.max()) + 0.05) if len(finite) else 1.05,
            )
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#999999", alpha=0.2)
        axis.set_xlim(steps[0] - 0.5, steps[-1] + 0.5)
    axes[-1].set_xlabel("Logged update index (zero based)")
    figure.suptitle(f"{title}\nRecorded training diagnostics — not held-out evaluation", fontsize=13, y=0.98)
    figure.legend(
        handles=[
            Patch(facecolor=colors[key], alpha=0.65, label=label)
            for key, label in (
                ("assisted", "Teacher-assisted rollout (β > 0)"),
                ("student_only", "Student-only rollout (β = 0)"),
                ("unknown", "Guidance not recorded"),
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.922),
        ncol=3,
        fontsize=9,
        frameon=False,
    )
    figure.text(
        0.5,
        0.015,
        "Gaps remain missing. Episode outcomes may span guidance phases; training success is not an evaluation result.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.01, 0.035, 0.99, 0.89))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output stem, producing .png and .json")
    parser.add_argument("--title", help="Default: log directory name")
    args = parser.parse_args()
    records, metadata, provenance = read_snapshot(args.log_dir)
    report = build_report(records, metadata)
    report["snapshot_at_utc"] = datetime.now(UTC).isoformat()
    report["provenance"] = provenance
    report["provenance"]["plot_script_sha256"] = digest(Path(__file__).read_bytes())
    png, summary = args.output.with_suffix(".png"), args.output.with_suffix(".json")
    plot_report(report, png, title=args.title or args.log_dir.name)
    report["plot"] = {"path": str(png.resolve()), "sha256": digest(png.read_bytes())}
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "png": str(png),
                "json": str(summary),
                "last_logged_update_index": report["last_logged_update_index"],
                "observed_update_count": report["observed_update_count"],
                "scope": report["scope"],
            }
        )
    )


if __name__ == "__main__":
    main()
