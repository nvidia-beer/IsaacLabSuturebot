"""Accepted terminal measurements survive the native environment's selective reset."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_suturebot.evaluate import terminal_outcome_fields
from isaaclab_suturebot.tasks.env import SutureEnv
from isaaclab_suturebot.terminal_evidence import terminal_snapshot


def test_pre_reset_capture_survives_actual_selective_reset_hook(monkeypatch):
    env = object.__new__(SutureEnv)
    env._is_closed = True  # No constructed native application to close in this CPU fixture.
    env.cfg = SimpleNamespace(
        sim=SimpleNamespace(dt=1),
        decimation=1,
        episode_length_s=10,
        events=None,
        action_noise_model=None,
        observation_noise_model=None,
    )
    env.sim = SimpleNamespace(device="cpu")
    env.scene = SimpleNamespace(num_envs=3, reset=Mock())
    env.episode_length_buf = torch.tensor([4, 3, 10])
    env.actions = torch.full((3, 6), 0.2)
    env.extras = {}
    env._stereo_history = SimpleNamespace(reset=Mock())
    snapshots = [
        {
            "needle_pose": np.array([index, 0.2, 0.3, 0, 0, 0, 1.0]),
            "target_pose": np.array([index + 0.01, 0.2, 0.3, 0, 0, 0, 1.0]),
            "needle_velocity": np.array([0.003, 0.004, 0, 0, 6, 8.0]),
            "diagnostics": {
                "status": "inside",
                "engaged_track_length_m": 0.001 + index,
                "physical_time_s": 0.5 + index,
                "failure_reason": None,
            },
        }
        for index in range(3)
    ]
    metrics = {
        "success": np.array([True, False, False]),
        "failure": np.zeros(3, dtype=bool),
        "extraction_clearance_lower_bound_m": np.array([0.000123, np.nan, -0.000321]),
    }
    env._task_result = (np.array([1.0, 0.0, 0.0]), np.array([True, False, False]), metrics)

    def reset_worlds(ids):
        for index in ids:
            snapshots[index]["needle_pose"][:] = 99
            snapshots[index]["target_pose"][:] = 98
            snapshots[index]["needle_velocity"][:] = 0
            snapshots[index]["diagnostics"].update(status="reset", engaged_track_length_m=0, physical_time_s=0)

    env.suture_solver = SimpleNamespace(
        observations=snapshots, reset_worlds=Mock(side_effect=reset_worlds), synchronize_state=Mock()
    )
    env.progress = SimpleNamespace(
        reset=Mock(side_effect=lambda ids: metrics["extraction_clearance_lower_bound_m"].fill(99))
    )
    monkeypatch.setattr("isaaclab_suturebot.tasks.env.NewtonManager.get_state_0", lambda: "mirror")

    terminated, timed_out = env._get_dones()
    assert terminated.tolist() == [True, False, False]
    assert timed_out.tolist() == [False, False, True]
    assert set(env.extras["suturebot_terminal"]) == {0, 2}
    env._reset_idx(torch.tensor([0, 2]))

    # Native reset is unchanged, including the still-active world's actions/state.
    env.suture_solver.reset_worlds.assert_called_once_with([0, 2])
    env.suture_solver.synchronize_state.assert_called_once_with("mirror")
    assert env.episode_length_buf.tolist() == [0, 3, 0]
    assert torch.equal(env.actions[1], torch.full((6,), 0.2))
    assert snapshots[1]["diagnostics"]["status"] == "inside"
    assert snapshots[0]["diagnostics"]["status"] == "reset"
    first = terminal_outcome_fields(env.extras, 0)
    timeout = terminal_outcome_fields(env.extras, 2)
    assert first["terminal_evidence"] == {
        "extraction_clearance_lower_bound_m": 0.000123,
        "linear_speed_m_s": 0.005,
        "angular_speed_rad_s": 10.0,
        "engaged_track_length_m": 0.001,
        "status": "inside",
    }
    assert timeout["terminal_evidence"]["extraction_clearance_lower_bound_m"] == -0.000321
    assert first["terminal_state"]["needle_pose_xyzw"] == [0, 0.2, 0.3, 0, 0, 0, 1]
    assert first["terminal_state"]["command_target_pose_xyzw"][0] == 0.01
    assert first["terminal_state"]["needle_velocity_world"] == [0.003, 0.004, 0, 0, 6, 8]
    assert first["terminal_state"]["physical_time_s"] == 0.5
    env.extras["suturebot_terminal"][0]["terminal_state"]["needle_pose_xyzw"][0] = 88
    assert first["terminal_state"]["needle_pose_xyzw"][0] == 0

    # The next nonterminal step exposes no stale result, while saved first-episode data remain valid.
    env._task_result = (np.zeros(3), np.zeros(3, dtype=bool), metrics)
    env._get_dones()
    assert env.extras["suturebot_terminal"] == {}
    assert terminal_outcome_fields(env.extras, 0) == {"terminal_evidence": None, "terminal_state": None}
    json.dumps(first, allow_nan=False)


def test_missing_and_nonfinite_terminal_diagnostics_remain_json_null():
    observation = {
        "needle_pose": [0, 0, 0, 0, 0, np.inf, 1],
        "needle_velocity": [np.nan, 0, 0, 0, 0, np.inf],
        "diagnostics": {"engaged_track_length_m": None, "physical_time_s": np.nan},
    }
    result = terminal_snapshot(observation, {"extraction_clearance_lower_bound_m": [np.nan]}, 0)
    assert all(value is None for value in result["terminal_evidence"].values())
    assert all(value is None for value in result["terminal_state"].values())
    json.dumps(result, allow_nan=False)


def test_no_terminal_extras_never_invent_measurements_from_reset_observations():
    assert terminal_outcome_fields({"suturebot": {"success": [True]}}, 0) == {
        "terminal_evidence": None,
        "terminal_state": None,
    }
