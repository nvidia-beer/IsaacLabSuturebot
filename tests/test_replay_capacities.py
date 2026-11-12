"""CLI capacity overrides reach the actual replay rings and checkpoint metadata."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from rsl_rl.runners import DistillationRunner
from tensordict import TensorDict

from isaaclab_suturebot.tasks.agents import runner_config, student_config
from isaaclab_suturebot.train import configure_replay_algorithm, main, parser, resolve_replay_capacities


def test_omitted_capacity_defaults_preserve_both_algorithms():
    args = parser().parse_args([])
    assert resolve_replay_capacities(False, args.replay_expert_capacity, args.replay_recent_capacity) == (2048, 2048)
    assert resolve_replay_capacities(True) == (2048, 2048)
    cfg = student_config()
    ordinary = runner_config(cfg)
    configure_replay_algorithm(cfg, enabled=False, seed=4)
    assert runner_config(cfg) == ordinary
    configure_replay_algorithm(cfg, enabled=True, seed=4)
    assert runner_config(cfg)["algorithm"]["replay_expert_capacity"] == 2048
    assert runner_config(cfg)["algorithm"]["replay_recent_capacity"] == 2048


@pytest.mark.parametrize("invalid", [0, -1, 2.5, True, float("inf"), float("nan")])
@pytest.mark.parametrize("which", [0, 1])
def test_replay_capacities_require_positive_integers(invalid, which):
    values = [2048, 2048]
    values[which] = invalid
    with pytest.raises(ValueError, match="positive integers"):
        resolve_replay_capacities(True, *values)


@pytest.mark.parametrize("option", ["--replay-expert-capacity", "--replay-recent-capacity"])
@pytest.mark.parametrize(
    "enabled, value, error", [(False, "2048", "require --replay"), (True, "0", "positive integers")]
)
def test_invalid_cli_capacity_fails_before_gate(monkeypatch, option, enabled, value, error):
    gate = Mock(side_effect=AssertionError("Invalid replay capacity reached physics validation"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    flags = ["--replay-distillation"] if enabled else []
    monkeypatch.setattr("sys.argv", ["train", "--mode", "student", option, value, *flags])
    with pytest.raises(ValueError, match=error):
        main()
    gate.assert_not_called()


@pytest.mark.parametrize("option", ["--replay-expert-capacity", "--replay-recent-capacity"])
def test_fractional_cli_capacity_is_not_truncated(option):
    with pytest.raises(SystemExit):
        parser().parse_args([option, "2.5"])


@pytest.mark.parametrize("expert_size, recent_size", [(8192, 2048), (2048, 3072)])
def test_custom_capacities_serialize_and_initialize_actual_rings_and_metadata(expert_size, recent_size):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = parser().parse_args(
            [
                "--replay-distillation",
                "--replay-expert-capacity",
                str(expert_size),
                "--replay-recent-capacity",
                str(recent_size),
            ]
        )
        expert, recent = resolve_replay_capacities(True, args.replay_expert_capacity, args.replay_recent_capacity)
        cfg = student_config()
        cfg.num_steps_per_env = 1
        configure_replay_algorithm(cfg, enabled=True, seed=17, expert_capacity=expert, recent_capacity=recent)
        serialized = json.loads(json.dumps(runner_config(cfg)))
        assert serialized["algorithm"]["replay_expert_capacity"] == expert_size
        assert serialized["algorithm"]["replay_recent_capacity"] == recent_size
        assert serialized["obs_groups"]["student"] == ["stereo_rgb"]
        obs = TensorDict({"stereo_rgb": torch.zeros(2, 12, 32, 48), "teacher_state": torch.zeros(2, 43)}, [2])
        env = SimpleNamespace(get_observations=lambda: obs, num_envs=2, num_actions=6, cfg={}, device="cpu")
        runner = DistillationRunner(env, serialized, log_dir=None, device="cpu")
        assert runner.alg.expert_replay.capacity == expert_size
        assert runner.alg.recent_replay.capacity == recent_size
        metadata = runner.alg.save()["replay_distillation"]
        assert metadata["configuration"]["replay_expert_capacity"] == expert_size
        assert metadata["configuration"]["replay_recent_capacity"] == recent_size
        assert metadata["allocated_cpu_bytes"] == 0  # Buffers allocate only on actual capture.
        assert metadata["expert_records"] == 0
    finally:
        torch.set_num_threads(previous)


def test_main_records_explicit_capacities_before_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *args, **kwargs: {"device": "cpu", "solver_fingerprint": "fixture", "runtime_identity": {}},
    )
    monkeypatch.setattr(
        "isaaclab_suturebot.checkpoints.validate_checkpoint", lambda *args, **kwargs: {"mode": "teacher"}
    )

    class BeforePhysics(Exception):
        pass

    monkeypatch.setattr("isaaclab.app.launch_simulation", Mock(side_effect=BeforePhysics))
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            "--mode",
            "student",
            "--checkpoint",
            "teacher.pt",
            "--device",
            "cpu",
            "--replay-distillation",
            "--teacher-guidance",
            "1",
            "1",
            "--replay-expert-capacity",
            "8192",
            "--replay-recent-capacity",
            "1024",
            "--output",
            str(tmp_path),
        ],
    )
    with pytest.raises(BeforePhysics):
        main()
    metadata = json.loads((tmp_path / "run.json").read_text())
    actual = metadata["runner_configuration"]["algorithm"]
    assert actual["replay_expert_capacity"] == 8192
    assert actual["replay_recent_capacity"] == 1024
    assert metadata["runner_configuration"]["obs_groups"]["student"] == ["stereo_rgb"]
