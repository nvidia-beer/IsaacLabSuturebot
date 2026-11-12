"""First-episode accounting and provenance contracts with explicit fake physics."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from isaaclab_suturebot.feedback_reference import FeedbackReferenceParameters

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_feedback_reference.py"
SPEC = importlib.util.spec_from_file_location("feedback_check_test_module", SCRIPT)
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


class FakePool:
    """Reuse snapshots deliberately: reports must retain terminal copies."""

    def __init__(self, config=None, num_envs=8, log_dir=None):
        self.steps = 0
        self.actions = []
        self.items = [
            {
                "env_id": index,
                "needle_pose": np.array([0, 0, 0, 0, 0, 0, 1], dtype=float),
                "target_pose": np.array([0, 0, 0, 0, 0, 0, 1], dtype=float),
                "needle_velocity": np.zeros(6),
                "diagnostics": {"physical_time_s": 0, "interaction_events": []},
            }
            for index in range(num_envs)
        ]

    def observe(self):
        return self.items

    def step(self, actions):
        self.actions.append(actions.copy())
        self.steps += 1
        for item in self.items:
            item["diagnostics"]["physical_time_s"] = self.steps / 60
            item["diagnostics"]["interaction_events"].append({"step": self.steps})
            item["needle_pose"][0] = self.steps
            item["needle_velocity"][:] = [0.003 * self.steps, 0.004 * self.steps, 0, 0, 0, self.steps]
            item["diagnostics"]["engaged_track_length_m"] = self.steps * 1e-6
            item["diagnostics"]["status"] = "outside"
        return self.items

    def reset(self, *args):
        raise AssertionError("Reference comparison must never reset a completed world")

    def geometry(self):
        return {"entry_position": np.zeros(3), "exit_position": np.ones(3), "insertion_plan": {"test": True}}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class FakeController:
    parameters = FeedbackReferenceParameters()

    def __init__(self, *args, **kwargs):
        self.calls = []

    def __call__(self, observations):
        self.calls.append([item["env_id"] for item in observations])
        return np.full((len(observations), 6), 0.5, dtype=np.float32)

    def decision(self, item):
        return {"pose": item["needle_pose"], "source_step": int(item["needle_pose"][0])}


class FakeTask:
    tolerance = 0.001

    def __init__(self, *args, **kwargs):
        self.steps = 0

    def update(self, observations, actions):
        self.steps += 1
        count = len(observations)
        done = np.zeros(count, dtype=bool)
        done[0] = True
        done[1] = self.steps >= 2
        success = np.zeros(count, dtype=bool)
        success[0] = self.steps == 1
        failure = done & ~success
        error = np.full(count, np.nan)
        error[0] = self.steps * 0.00001
        metrics = {
            "success": success,
            "failure": failure,
            "valid_entry": success.copy(),
            "valid_exit": success.copy(),
            "first_entry_error_m": error,
            "final_exit_error_m": error.copy(),
            "extraction_clearance_lower_bound_m": error.copy(),
        }
        return np.zeros(count), done, metrics


def test_first_terminal_outcomes_are_frozen_and_completed_actions_are_zero():
    pool, controller, task = FakePool(), FakeController(), FakeTask()
    outcomes, steps = checker.collect_first_episodes(pool, controller, task, num_envs=8, max_steps=3)
    assert steps == 3 and len(outcomes) == 8
    assert outcomes[0]["success"] and not outcomes[0]["failure"]
    assert outcomes[0]["steps"] == 1
    assert outcomes[0]["first_entry_error_m"] == 0.00001
    assert outcomes[0]["terminal_needle_pose"][0] == 1
    assert outcomes[0]["terminal_evidence"] == {
        "extraction_clearance_lower_bound_m": 0.00001,
        "linear_speed_m_s": 0.005,
        "angular_speed_rad_s": 1.0,
        "engaged_track_length_m": 1e-6,
        "status": "outside",
    }
    assert outcomes[1]["terminal_evidence"]["linear_speed_m_s"] == 0.01
    assert outcomes[1]["terminal_evidence"]["angular_speed_rad_s"] == 2.0
    assert outcomes[1]["terminal_evidence"]["extraction_clearance_lower_bound_m"] is None
    assert outcomes[0]["interaction_events"] == [{"step": 1}]
    assert outcomes[0]["first_pre_action_feedback"]["source_step"] == 0
    assert outcomes[0]["first_pre_action_feedback"]["pose"][0] == 0
    assert outcomes[1]["failure"] and outcomes[1]["steps"] == 2
    assert all(item["timeout"] and item["steps"] == 3 for item in outcomes[2:])
    assert all(item["first_entry_error_m"] is None for item in outcomes[1:])
    np.testing.assert_array_equal(pool.actions[1][0], 0)
    np.testing.assert_array_equal(pool.actions[2][:2], 0)
    assert controller.calls == [list(range(8)), list(range(1, 8)), list(range(2, 8))]
    json.dumps(outcomes, allow_nan=False)


def test_terminal_on_final_allowed_step_is_not_also_timeout():
    outcomes, steps = checker.collect_first_episodes(FakePool(), FakeController(), FakeTask(), num_envs=8, max_steps=2)
    assert steps == 2
    assert outcomes[1]["failure"] and not outcomes[1]["timeout"]
    assert all(item["timeout"] for item in outcomes[2:])


def test_bad_reference_commands_fail_before_physics_step():
    pool = FakePool()
    with pytest.raises(ValueError, match="finite bounded"):
        checker.collect_first_episodes(
            pool, lambda observations: np.full((len(observations), 6), np.nan), FakeTask(), num_envs=8, max_steps=2
        )
    assert not pool.actions


@pytest.mark.parametrize(
    "arguments",
    [
        ["--num-envs", "7"],
        ["--episode-seconds", "0"],
        ["--episode-seconds", "nan"],
        ["--reset-position-noise", "-1"],
        ["--reset-position-noise", "inf"],
        ["--seed", "-1"],
    ],
)
def test_invalid_cli_values_are_rejected_before_worker_start(arguments):
    with pytest.raises(SystemExit) as error:
        checker.parse_args(arguments)
    assert error.value.code == 2


def test_guarded_script_help_works_in_a_separate_interpreter():
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=True)
    assert "--reference {feedback,clock}" in result.stdout
    assert "--reset-position-noise" in result.stdout
    assert "--gate" in result.stdout


def test_report_binds_actual_configuration_sources_and_gate_and_serializes_strictly(tmp_path, monkeypatch):
    from newton_solver_suturebot import parallel

    from isaaclab_suturebot import curriculum, feedback_reference, scaling

    gate_path, output = tmp_path / "gate.json", tmp_path / "check.json"
    gate = {"solver_fingerprint": "test-only-fake-physics", "runtime_identity": {"test": True}}
    gate_path.write_text(json.dumps(gate))
    calls = []

    def validate(path, **kwargs):
        calls.append(kwargs)
        return gate

    monkeypatch.setattr(parallel, "ParallelSutureScenes", FakePool)
    monkeypatch.setattr(curriculum, "TaskProgress", FakeTask)
    monkeypatch.setattr(feedback_reference, "FeedbackReferenceController", FakeController)
    monkeypatch.setattr(scaling, "validate_gate", validate)
    report = checker.main(
        [
            "--gate",
            str(gate_path),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--episode-seconds",
            "0.05",
            "--reset-position-noise",
            "0",
            "--seed",
            "17",
        ]
    )
    assert len(calls) == 2 and all(call["num_envs"] == 8 for call in calls)
    assert all(call["device"] == "cpu" and call["config"].seed == 17 for call in calls)
    assert report["successes"] == 1 and report["failures"] == 1 and report["timeouts"] == 6
    assert report["physical_scene_configuration"]["reset_position_noise_m"] == 0
    assert report["runtime_identity"] == gate["runtime_identity"]
    assert report["scaling_gate"] == gate
    assert len(report["scaling_evidence_sha256"]) == 64
    assert len(report["source_sha256"]) == 6
    assert "isaaclab_suturebot/terminal_evidence.py" in report["source_sha256"]
    assert report["extraction_success_requirements"]["linear_speed_m_s"] == {"operator": "<", "limit": 0.01}
    assert report["extraction_success_requirements"]["angular_speed_rad_s"] is None
    assert report["extraction_success_requirements"]["dwell_time_s"] is None
    assert report["learned_policy"] is False and report["automatic_resets"] is False
    assert json.loads(output.read_text()) == report


def test_rejected_gate_prevents_worker_construction(tmp_path, monkeypatch):
    from newton_solver_suturebot import parallel

    from isaaclab_suturebot import scaling

    def reject(*args, **kwargs):
        raise ValueError("Gate failed")

    def unexpected_pool(*args, **kwargs):
        raise AssertionError("Workers must not start before gate validation")

    monkeypatch.setattr(scaling, "validate_gate", reject)
    monkeypatch.setattr(parallel, "ParallelSutureScenes", unexpected_pool)
    with pytest.raises(ValueError, match="Gate failed"):
        checker.main(["--gate", str(tmp_path / "missing.json"), "--output", str(tmp_path / "report.json")])
