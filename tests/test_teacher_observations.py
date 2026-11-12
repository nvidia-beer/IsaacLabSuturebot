"""Teacher action-history ablation and completed-episode logging contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab_suturebot.checkpoints import configure_teacher_observations, teacher_action_history_contract
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.tasks.env import SutureEnv, completed_episode_log
from isaaclab_suturebot.tasks.env_cfg import SutureEnvCfg


@pytest.mark.parametrize("enabled", [True, False])
def test_native_observation_groups_share_mask_and_preserve_proprioception(enabled):
    states = np.arange(86, dtype=np.float32).reshape(2, 43)
    proprio = np.arange(34, dtype=np.float32).reshape(2, 17)
    fake = SimpleNamespace(
        actions=torch.full((2, 6), 0.4),
        snapshots=[],
        device="cpu",
        cfg=SimpleNamespace(teacher_action_history=enabled, stereo=False),
        progress=SimpleNamespace(features=lambda *args: states, proprioception=lambda *args: proprio),
    )
    actual = SutureEnv._get_observations(fake)
    for group in ("policy", "critic", "teacher_state"):
        assert actual[group].shape == (2, 43)
        np.testing.assert_array_equal(actual[group][:, :30], states[:, :30])
        np.testing.assert_array_equal(actual[group][:, 36:], states[:, 36:])
        np.testing.assert_array_equal(actual[group][:, 30:36], states[:, 30:36] if enabled else 0)
    np.testing.assert_array_equal(actual["proprioception"], proprio)
    np.testing.assert_array_equal(states, np.arange(86, dtype=np.float32).reshape(2, 43))


def test_legacy_and_default_contract_keep_action_history():
    assert SutureEnvCfg().teacher_action_history is True
    assert teacher_action_history_contract() is True
    assert teacher_action_history_contract({"mode": "teacher"}) is True
    cfg = SimpleNamespace(teacher_action_history=False)
    configure_teacher_observations(cfg, {"mode": "student"})
    assert cfg.teacher_action_history is True
    states = np.arange(43, dtype=np.float32)[None]
    np.testing.assert_array_equal(teacher_states(states), states)


def test_checkpoint_restores_mask_for_teacher_and_student_and_rejects_conflicts():
    for mode in ("teacher", "student"):
        cfg = SimpleNamespace(teacher_action_history=True)
        metadata = {
            "mode": mode,
            "teacher_action_history": False,
            "environment_configuration": {"teacher_action_history": False},
        }
        configure_teacher_observations(cfg, metadata)
        assert cfg.teacher_action_history is False
        with pytest.raises(ValueError, match="differs"):
            configure_teacher_observations(cfg, metadata, teacher_action_history=True)
        metadata["environment_configuration"]["teacher_action_history"] = True
        with pytest.raises(ValueError, match="conflicts"):
            configure_teacher_observations(cfg, metadata)
    assert teacher_action_history_contract({"environment_configuration": {"teacher_action_history": False}}) is False
    with pytest.raises(ValueError, match="boolean"):
        teacher_action_history_contract({"teacher_action_history": "false"})


def test_logging_counts_only_completed_worlds_and_reports_missing_error_evidence():
    metrics = {
        "success": np.array([True, True, False, True]),
        "failure": np.array([False, True, False, False]),
        "valid_entry": np.array([True, True, False, True]),
        "first_entry_error_m": np.array([0.0002, 99, np.nan, 88]),
    }
    fake = SimpleNamespace(
        _evaluate_task=lambda: (None, np.array([True, False, False, False]), metrics),
        device="cpu",
        episode_length_buf=torch.tensor([10, 2, 10, 3]),
        max_episode_length=10,
        extras={},
        snapshots=[{"needle_velocity": np.zeros(6), "diagnostics": {}} for _ in range(4)],
    )
    terminal, timeout = SutureEnv._get_dones(fake)
    np.testing.assert_array_equal(terminal, [True, False, False, False])
    np.testing.assert_array_equal(timeout, [False, False, True, False])
    log = fake.extras["log"]
    assert log["completed_episodes"] == 2
    assert log["completed_successes"] == 1
    assert log["completed_failures"] == 0
    assert log["completed_timeouts"] == 1
    assert log["valid_entry_count"] == 1
    assert float(log["first_entry_error_m_sum"]) == pytest.approx(0.0002)
    assert log["first_entry_error_m_valid_count"] == 1
    assert log["first_entry_error_m_missing_count"] == 1
    assert "success" not in log
    assert all(torch.isfinite(value).all() for value in log.values())
    fake._evaluate_task = lambda: (None, np.zeros(4, dtype=bool), metrics)
    fake.episode_length_buf.fill_(fake.max_episode_length - 1)
    _, timeout = SutureEnv._get_dones(fake)
    assert not timeout.any()
    assert fake.extras["log"] == {}


def test_rsl_concatenation_weights_rates_by_completed_episode_not_batch():
    first = completed_episode_log(
        {"success": [True, False, False], "failure": [False, False, False]},
        [True, False, False],
        [False, False, False],
        device="cpu",
    )
    second = completed_episode_log(
        {"success": [False, True, False], "failure": [True, False, False]},
        [True, True, True],
        [False, False, True],
        device="cpu",
    )
    # RSL5.5 Logger.log concatenates each key's tensors before mean(). The
    # unequal termination batches contain two successes over four episodes.
    assert torch.cat([first["success_rate"], second["success_rate"]]).mean() == 0.5
    assert torch.cat([first["failure_rate"], second["failure_rate"]]).mean() == 0.25
    assert torch.cat([first["timeout_rate"], second["timeout_rate"]]).mean() == 0.25
    assert first["success_rate"].shape == (1,)
    assert second["success_rate"].shape == (3,)
