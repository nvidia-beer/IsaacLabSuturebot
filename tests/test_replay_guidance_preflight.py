"""Reject unusable replay collection before any native physics workers start."""

from unittest.mock import Mock

import pytest

from isaaclab_suturebot.train import main, validate_replay_guidance


@pytest.mark.parametrize("schedule", [None, (0, 0), (0, 64)])
def test_replay_requires_positive_expert_collection_warmup(schedule):
    with pytest.raises(ValueError, match="positive warmup"):
        validate_replay_guidance(True, schedule)


@pytest.mark.parametrize("schedule", [None, (0, 0), (0, 64), (32, 64)])
def test_ordinary_distillation_guidance_is_unchanged(schedule):
    validate_replay_guidance(False, schedule)


def test_replay_accepts_explicit_expert_collection():
    validate_replay_guidance(True, (32, 64))


@pytest.mark.parametrize("guidance", [[], ["--teacher-guidance", "0", "64"]])
def test_missing_expert_warmup_rejected_before_simulation(monkeypatch, guidance):
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *args, **kwargs: {"device": "cuda:0", "solver_fingerprint": "test", "runtime_identity": {}},
    )
    monkeypatch.setattr(
        "isaaclab_suturebot.checkpoints.validate_checkpoint",
        lambda *args, **kwargs: {"mode": "teacher"},
    )
    launch = Mock(side_effect=AssertionError("Invalid replay run launched native physics"))
    monkeypatch.setattr("isaaclab.app.launch_simulation", launch)
    monkeypatch.setattr(
        "sys.argv",
        ["train", "--mode", "student", "--checkpoint", "teacher.pt", "--replay-distillation", *guidance],
    )
    with pytest.raises(ValueError, match="positive warmup"):
        main()
    launch.assert_not_called()
