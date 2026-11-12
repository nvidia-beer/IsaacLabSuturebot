"""Parse real TensorBoard records without inventing training outcomes or phases."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

SPEC = importlib.util.spec_from_file_location("plot_training", Path(__file__).parents[1] / "scripts/plot_training.py")
plot_training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_training)


def write_scalar(writer, tag, step, value, wall_time):
    writer.add_event(
        Event(step=step, wall_time=wall_time, summary=Summary(value=[Summary.Value(tag=tag, simple_value=value)]))
    )


def test_actual_event_records_keep_missing_outcomes_and_guidance_unknown(tmp_path):
    (tmp_path / "run.json").write_text(
        json.dumps({"mode": "student", "iteration_start": 0, "teacher_guidance": {"warmup_updates": 100}})
    )
    writer = EventFileWriter(str(tmp_path))
    write_scalar(writer, "Loss/behavior", 0, 0.1, 10)
    write_scalar(writer, "Perf/collection_time", 0, 2, 10)
    write_scalar(writer, "Loss/teacher_fraction", 0, 1, 10)
    write_scalar(writer, "Loss/behavior", 2, 0.2, 20)
    write_scalar(writer, "Loss/behavior", 2, 0.15, 30)
    write_scalar(writer, "Perf/collection_time", 2, 3, 30)
    write_scalar(writer, "Loss/teacher_fraction", 2, 0, 30)
    write_scalar(writer, "Episode/success_rate", 2, 0.5, 30)
    write_scalar(writer, "Loss/behavior", 4, 0.01, 40)
    write_scalar(writer, "Perf/collection_time", 4, float("nan"), 40)
    writer.close()
    records, metadata, provenance = plot_training.read_snapshot(tmp_path)
    report = plot_training.build_report(records, metadata)
    assert report["steps"] == [0, 1, 2, 3, 4]
    assert report["metrics"]["episode_success"]["values"] == [None, None, 0.5, None, None]
    assert report["metrics"]["behavior"]["values"] == pytest.approx([0.1, None, 0.15, None, 0.01])
    assert report["metrics"]["behavior"]["duplicate_records"] == 1
    assert report["metrics"]["collection_seconds"]["nonfinite_steps"] == [4]
    assert report["metrics"]["collection_seconds"]["last_recorded_value"] is None
    assert report["rollout_guidance"]["phase_by_step"] == ["assisted", "unknown", "student_only", "unknown", "unknown"]
    assert report["rollout_guidance"]["coefficient_is_a_loss"] is False
    assert report["observed_update_count"] == 3
    assert report["complete_behavior_and_collection_update_count"] == 2
    assert report["last_logged_update_index"] == 4
    assert len(provenance["event_prefixes"]) == 1
    assert json.dumps(report, allow_nan=False)
    image = tmp_path / "training.png"
    plot_training.plot_report(report, image, title="Recorded fixture")
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_live_append_keeps_previous_snapshot_hash_verifiable(tmp_path):
    writer = EventFileWriter(str(tmp_path))
    write_scalar(writer, "Loss/behavior", 0, 0.2, 10)
    writer.flush()
    records, metadata, provenance = plot_training.read_snapshot(tmp_path)
    before = plot_training.build_report(records, metadata)
    write_scalar(writer, "Loss/behavior", 1, 0.1, 20)
    writer.close()
    records, metadata, _ = plot_training.read_snapshot(tmp_path)
    after = plot_training.build_report(records, metadata)
    assert before["last_logged_update_index"] == 0
    assert after["last_logged_update_index"] == 1
    prefix = provenance["event_prefixes"][0]
    data = Path(prefix["path"]).read_bytes()[: prefix["prefix_bytes"]]
    assert hashlib.sha256(data).hexdigest() == prefix["prefix_sha256"]
    assert before["rollout_guidance"]["phase_by_step"] == ["unknown"]


def test_latest_nonfinite_record_remains_gap_instead_of_reviving_old_success():
    report = plot_training.build_report(
        {
            "Loss/behavior": [{"step": 7, "value": 0.1, "wall_time": 12}],
            "Episode/success_rate": [
                {"step": 7, "value": 1, "wall_time": 10},
                {"step": 7, "value": float("inf"), "wall_time": 11},
            ],
        }
    )
    assert report["metrics"]["episode_success"]["values"] == [None]
    assert report["metrics"]["episode_success"]["nonfinite_steps"] == [7]
    assert report["metrics"]["episode_success"]["duplicate_records"] == 1
    assert report["rollout_guidance"]["phase_by_step"] == ["unknown"]


def test_no_training_records_fail_without_fabricating_zero_metrics(tmp_path):
    with pytest.raises(ValueError, match="No TensorBoard"):
        plot_training.read_snapshot(tmp_path)
    with pytest.raises(ValueError, match="No requested training metrics"):
        plot_training.build_report({})


def test_report_marks_recorded_guidance_only_not_planned_or_last_metadata_fraction():
    report = plot_training.build_report(
        {"Loss/behavior": [{"step": 100, "value": 0.01, "wall_time": 10}]},
        {"iteration_start": 100, "teacher_guidance": {"teacher_fraction": 0, "warmup_updates": 0, "decay_updates": 0}},
    )
    assert report["rollout_guidance"]["student_only_recorded_updates"] == 0
    assert report["rollout_guidance"]["unknown_updates"] == 1
    assert report["steps"] == [100]
