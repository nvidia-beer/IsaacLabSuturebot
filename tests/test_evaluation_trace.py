"""Numerical trace semantics across auto-reset boundaries; no physical rollout."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from isaaclab_suturebot.evaluate import freeze_completed_actions
from isaaclab_suturebot.evaluation_trace import EvaluationTrace, file_sha256


def snapshots():
    return [
        {
            "env_id": index,
            "reset_count": 0,
            "needle_pose": np.array([index, 0, 0, 0, 0, 0, 1], dtype=float),
            "target_pose": np.array([index, 0, 0, 0, 0, 0, 1], dtype=float),
            "needle_velocity": np.zeros(6),
            "tip_position": np.zeros(3),
            "diagnostics": {"physical_time_s": 0.0},
        }
        for index in range(2)
    ]


def metrics():
    return {
        "success": np.array([True, False]),
        "failure": np.zeros(2, dtype=bool),
        "valid_entry": np.array([True, False]),
        "valid_exit": np.array([True, False]),
        "first_entry_error_m": np.array([0.0001, np.nan]),
        "final_exit_error_m": np.array([0.0002, np.nan]),
        "extraction_clearance_lower_bound_m": np.array([0.0001, -np.inf]),
    }


def evaluation():
    return {
        "controller": "teacher",
        "checkpoint_metadata": {"validated_checkpoint_sha256": "ab" * 32},
        "environment_configuration": {"teacher_action_history": False, "stereo": False},
        "runtime_identity": {"test_fixture": True},
        "camera": None,
    }


def test_trace_preserves_pre_action_values_first_episode_masks_and_terminal_metrics(tmp_path):
    trace = EvaluationTrace(2)
    items = snapshots()
    teacher = torch.zeros(2, 43)
    actions = torch.full((2, 6), 0.25)
    task = metrics()
    trace.before_step(items, teacher, actions)
    # Simulate auto-reset mutating environment-owned buffers before trace finish.
    items[0]["needle_pose"][0] = 100
    items[0]["reset_count"] = 1
    actions[0] = 0
    teacher[0] = 99
    trace.after_step(torch.ones(2), torch.tensor([1, 0]), torch.tensor([False, False]), task)
    task["first_entry_error_m"][0] = 999
    trace.before_step(items, teacher, actions)
    trace.after_step(torch.ones(2), torch.tensor([1, 0]), torch.tensor([False, False]), metrics())
    items[0]["reset_count"] = 2
    trace.before_step(items, teacher, actions)
    trace.after_step(torch.ones(2), torch.tensor([0, 1]), torch.tensor([False, True]), metrics())
    path = tmp_path / "trace.npz"
    report = trace.save(path, evaluation())
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind != "O" for key in archive.files)
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["schema_version"] == 1
        assert metadata["checkpoint_sha256"] == "ab" * 32
        assert metadata["evaluation"] == evaluation()
        np.testing.assert_array_equal(archive["first_episode_mask"], [[True, True], [False, True], [False, True]])
        np.testing.assert_array_equal(archive["reset_count"][:, 0], [0, 1, 2])
        assert archive["needle_pose"][0, 0, 0] == 0
        np.testing.assert_array_equal(archive["teacher_state"][0, 0], 0)
        np.testing.assert_array_equal(archive["executed_actions"][0, 0], 0.25)
        np.testing.assert_array_equal(archive["executed_actions"][1:, 0], 0)
        assert archive["task_first_entry_error_m"][0, 0] == 0.0001
        assert np.isnan(archive["task_first_entry_error_m"][0, 1])
        assert np.isneginf(archive["task_extraction_clearance_lower_bound_m"][0, 1])
        assert metadata["array_schema"]["teacher_state"]["shape"] == [3, 2, 43]
        assert "first terminal transition inclusive" in metadata["conventions"]["first_episode_mask"]
    assert report["sha256"] == file_sha256(path)
    assert Path(report["path"]) == path


def test_freezing_completed_worlds_does_not_mutate_policy_output_or_active_action():
    policy_buffer = torch.tensor([[2.0] * 6, [-0.25] * 6])
    original = policy_buffer.clone()
    frozen = freeze_completed_actions(policy_buffer, [{"success": True}, None])
    torch.testing.assert_close(policy_buffer, original)
    torch.testing.assert_close(frozen[0], torch.zeros(6))
    torch.testing.assert_close(frozen[1], original[1])
    assert frozen.data_ptr() != policy_buffer.data_ptr()
    trace = EvaluationTrace(2)
    trace.before_step(snapshots(), torch.zeros(2, 43), frozen.clamp(-1, 1))
    with pytest.raises(ValueError, match="shape"):
        freeze_completed_actions(torch.ones(2, 5), [None, None])


@pytest.mark.parametrize("field", ["teacher_state", "actions", "needle_pose", "world_order"])
def test_invalid_pre_action_contract_is_rejected(field):
    trace, items = EvaluationTrace(2), snapshots()
    teacher, actions = np.zeros((2, 43)), np.zeros((2, 6))
    if field == "teacher_state":
        teacher = np.zeros((2, 17))
    elif field == "actions":
        actions[0, 0] = 1.1
    elif field == "needle_pose":
        items[0]["needle_pose"][0] = np.nan
    else:
        items.reverse()
    with pytest.raises(ValueError):
        trace.before_step(items, teacher, actions)


def test_pending_step_missing_checkpoint_identity_and_inconsistent_timeout_are_rejected(tmp_path):
    trace = EvaluationTrace(2)
    with pytest.raises(ValueError, match="complete control step"):
        trace.save(tmp_path / "empty.npz", evaluation())
    trace.before_step(snapshots(), np.zeros((2, 43)), np.zeros((2, 6)))
    with pytest.raises(ValueError, match="complete control step"):
        trace.save(tmp_path / "pending.npz", evaluation())
    with pytest.raises(ValueError, match="timeouts must terminate"):
        trace.after_step(np.zeros(2), np.zeros(2, dtype=bool), np.ones(2, dtype=bool), metrics())
    trace.after_step(np.zeros(2), np.ones(2, dtype=bool), np.ones(2, dtype=bool), metrics())
    with pytest.raises(ValueError, match="exact validated checkpoint"):
        trace.save(tmp_path / "unknown.npz", evaluation() | {"checkpoint_metadata": {}})
    result = trace.save(
        tmp_path / "reference.npz", evaluation() | {"controller": "reference", "checkpoint_metadata": None}
    )
    assert result["steps"] == 1


def test_metric_schema_cannot_change_mid_evaluation():
    trace = EvaluationTrace(2)
    trace.before_step(snapshots(), np.zeros((2, 43)), np.zeros((2, 6)))
    trace.after_step(np.zeros(2), np.zeros(2), np.zeros(2), metrics())
    trace.before_step(snapshots(), np.zeros((2, 43)), np.zeros((2, 6)))
    changed = metrics() | {"new_field": np.zeros(2)}
    with pytest.raises(ValueError, match="metric names"):
        trace.after_step(np.zeros(2), np.zeros(2), np.zeros(2), changed)


def test_discard_pending_preserves_completed_prefix_and_mask(tmp_path):
    trace = EvaluationTrace(2)
    trace.before_step(snapshots(), np.zeros((2, 43)), np.full((2, 6), 0.25))
    trace.after_step(np.ones(2), np.array([True, False]), np.zeros(2), metrics())
    trace.before_step(snapshots(), np.full((2, 43), 99), np.full((2, 6), 0.75))
    assert trace.discard_pending() is True
    assert trace.discard_pending() is False
    np.testing.assert_array_equal(trace.completed, [True, False])
    path = tmp_path / "partial.npz"
    assert trace.save(path, evaluation())["steps"] == 1
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["executed_actions"], np.full((1, 2, 6), 0.25))
        np.testing.assert_array_equal(archive["teacher_state"], np.zeros((1, 2, 43)))
        np.testing.assert_array_equal(archive["dones"], [[True, False]])


def test_explicit_empty_trace_records_metadata_without_fabricating_transition(tmp_path):
    trace = EvaluationTrace(2)
    trace.before_step(snapshots(), np.zeros((2, 43)), np.zeros((2, 6)))
    with pytest.raises(ValueError, match="complete control step"):
        trace.save(tmp_path / "pending.npz", evaluation(), allow_empty=True)
    trace.discard_pending()
    report = trace.save(tmp_path / "empty.npz", evaluation(), allow_empty=True)
    assert report["steps"] == 0
    with np.load(tmp_path / "empty.npz", allow_pickle=False) as archive:
        assert archive.files == ["metadata_json"]
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["steps"] == 0 and metadata["array_schema"] == {}
