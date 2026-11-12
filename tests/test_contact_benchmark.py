"""Interrupted reset measurements retain durable physical throughput evidence."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from scripts import benchmark_contact as contact


@pytest.fixture
def fake_scenes(monkeypatch, tmp_path):
    output = tmp_path / "contact.json"
    control = {"interrupt_reset": None, "interrupt_cleanup": False, "bad_reset": None, "physical_failure": False}
    checkpoints = []

    class Scenes:
        def __init__(self, config, *, num_envs, log_dir):
            self.config = config
            self.initial = [self.observation(index, 0) for index in range(num_envs)]
            self.states = copy.deepcopy(self.initial)
            self.reset_calls = 0
            self.frame = 0

        @staticmethod
        def observation(index, frame):
            pose = np.array([0.01 * index + 0.001 * frame, 0, 0, 0, 0, 0, 1], dtype=float)
            return {
                "env_id": index,
                "needle_pose": pose,
                "target_pose": pose.copy(),
                "needle_velocity": np.zeros(6),
                "tissue_positions": np.zeros((4, 3)),
                "tissue_velocities": np.zeros((4, 3)),
                "diagnostics": {
                    "status": "outside",
                    "entry_count": int(frame > 0),
                    "exit_count": int(frame > 0),
                    "failure_reason": "rejected physical step" if frame and control["physical_failure"] else None,
                    "physical_time_s": frame / 60,
                    "maximum_interface_force_N": 0,
                },
            }

        def __enter__(self):
            return self

        def __exit__(self, *args):
            if control["interrupt_cleanup"]:
                raise KeyboardInterrupt

        def observe(self):
            return copy.deepcopy(self.states)

        def geometry(self):
            return {"insertion_plan": {"initial_angle": 0, "finish_angle": 1, "radius": 0.01, "expected_passages": 1}}

        def step(self, actions):
            self.frame += 1
            self.states = [self.observation(index, self.frame) for index in range(len(self.states))]
            return self.observe()

        def reset(self, ids=None):
            self.reset_calls += 1
            # This reads the real disk checkpoint at the moment a reset starts,
            # rather than only inspecting the eventual exception handler output.
            checkpoints.append(json.loads(output.read_text()))
            if self.reset_calls == control["interrupt_reset"]:
                raise KeyboardInterrupt
            indices = list(range(len(self.states))) if ids is None else ids
            for index in indices:
                self.states[index] = copy.deepcopy(self.initial[index])
                if control["bad_reset"]:
                    field = control["bad_reset"]
                    if field in ("failure_reason", "status"):
                        self.states[index]["diagnostics"][field] = "stale value"
                    else:
                        self.states[index][field].flat[0] += 1
            return [copy.deepcopy(self.states[index]) for index in indices]

    monkeypatch.setattr(contact, "ParallelSutureScenes", Scenes)
    monkeypatch.setattr(contact, "pose_at", lambda plan, angle: np.array([0, 0, 0, 0, 0, 0, 1]))
    monkeypatch.setattr(contact, "action_to", lambda old, target, config: np.zeros(6))
    return output, control, checkpoints


@pytest.mark.parametrize(
    "reset_call,completed,phase", [(1, 0, "selected_resets"), (2, 1, "selected_resets"), (4, 3, "all_scenes_reset")]
)
def test_interrupted_reset_preserves_complete_physics_without_claiming_complete_resets(
    fake_scenes, reset_call, completed, phase
):
    output, control, checkpoints = fake_scenes
    control["interrupt_reset"] = reset_call
    with pytest.raises(KeyboardInterrupt):
        contact.benchmark(envs=2, frames=3, output=output, reset_timing=True)
    saved = json.loads(output.read_text())
    for report in (checkpoints[0], saved):
        assert report["schema_version"] == 1
        assert report["physical_complete"] and report["physical_passed"]
        assert report["completed_frames"] == report["frames"] == len(report["rows"]) == 3
        assert report["measured_env_steps_per_s"] > 0
        assert report["all_finite"] and report["all_entered"] and report["all_exited"] and report["all_failure_free"]
    assert saved["status"] == "interrupted" and saved["phase"] == phase
    assert saved["error"]["type"] == "KeyboardInterrupt"
    reset = saved["reset"]
    assert reset["requested"] and not reset["completed"]
    assert reset["selected_scene_trials_completed"] == completed == len(reset["selected_scene_wall_s"])
    assert reset["all_scenes_wall_s"] is None and reset["all_scenes_restored_initial_exactly"] is None
    assert saved["measured_env_steps_per_s"] == checkpoints[0]["measured_env_steps_per_s"]
    if reset_call == 4:
        assert reset["after_contact_restored_initial_exactly"] and reset["unselected_states_and_history_unchanged"]


def test_completed_resets_and_cleanup_are_reported_separately(fake_scenes):
    output, _, checkpoints = fake_scenes
    result = contact.benchmark(envs=2, frames=3, output=output, reset_timing=True)
    assert json.loads(json.dumps(result)) == json.loads(output.read_text())
    assert result["status"] == "complete" and result["phase"] == "finished"
    assert result["reset"]["completed"]
    assert result["reset"]["selected_scene_trials_completed"] == 3
    assert result["reset"]["all_scenes_wall_s"] >= 0
    assert result["reset"]["all_scenes_restored_initial_exactly"]
    assert [r["reset"]["selected_scene_trials_completed"] for r in checkpoints] == [0, 1, 2, 3]


def test_cleanup_interruption_cannot_claim_whole_benchmark_completed(fake_scenes):
    output, control, _ = fake_scenes
    control["interrupt_cleanup"] = True
    with pytest.raises(KeyboardInterrupt):
        contact.benchmark(envs=2, frames=3, output=output, reset_timing=True)
    report = json.loads(output.read_text())
    assert report["status"] == "interrupted" and report["phase"] == "cleanup"
    assert report["physical_passed"] and report["reset"]["completed"]


@pytest.mark.parametrize("field", [*contact.OBSERVED_RESET_FIELDS, "failure_reason", "status"])
def test_incorrect_reset_state_fails_without_erasing_valid_physical_report(fake_scenes, field):
    output, control, _ = fake_scenes
    control["bad_reset"] = field
    with pytest.raises(AssertionError):
        contact.benchmark(envs=2, frames=3, output=output, reset_timing=True)
    report = json.loads(output.read_text())
    assert report["status"] == "failed" and report["phase"] == "selected_resets"
    assert report["physical_passed"] and report["measured_env_steps_per_s"] > 0
    assert not report["reset"]["completed"] and report["reset"]["selected_scene_trials_completed"] == 0


def test_early_physical_failure_is_saved_and_does_not_run_reset_benchmark(fake_scenes):
    output, control, checkpoints = fake_scenes
    control["physical_failure"] = True
    report = contact.benchmark(envs=2, frames=3, output=output, reset_timing=True)
    assert json.loads(json.dumps(report)) == json.loads(output.read_text())
    assert report["status"] == "failed" and not report["physical_complete"] and not report["physical_passed"]
    assert report["completed_frames"] == len(report["rows"]) == 1
    assert not report["all_failure_free"]
    assert report["reset"]["requested"] and not report["reset"]["completed"]
    assert checkpoints == []


def test_no_reset_request_can_complete_without_claiming_reset_validation(fake_scenes):
    output, _, checkpoints = fake_scenes
    report = contact.benchmark(envs=2, frames=3, output=output)
    assert report["status"] == "complete" and report["physical_passed"]
    assert not report["reset"]["requested"] and not report["reset"]["completed"]
    assert checkpoints == []


def test_failed_atomic_replace_keeps_previous_report_and_removes_partial_file(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    before = {"status": "running", "phase": "selected_resets", "physical_complete": True}
    contact.atomic_report(path, before)

    def fail_replace(*args):
        raise OSError("interrupted before atomic rename")

    monkeypatch.setattr(contact.os, "replace", fail_replace)
    with pytest.raises(OSError):
        contact.atomic_report(path, {"status": "complete", "phase": "finished"})
    assert json.loads(path.read_text()) == before
    assert list(tmp_path.iterdir()) == [path]


def test_nonfinite_failure_diagnostics_are_portable_json_null(tmp_path):
    path = tmp_path / "report.json"
    contact.atomic_report(path, {"status": "failed", "value": np.float64(np.nan), "array": np.array([1, np.inf])})
    assert json.loads(path.read_text()) == {"status": "failed", "value": None, "array": [1, None]}
    assert "NaN" not in path.read_text() and "Infinity" not in path.read_text()
