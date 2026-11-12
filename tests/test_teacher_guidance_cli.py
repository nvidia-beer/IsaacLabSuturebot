"""Guidance CLI preflight and deployment isolation using the actual CPU runner."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from test_student_initialization import make_runner

from isaaclab_suturebot.train import main, parser, validate_guidance_checkpoint, validate_student_guidance


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--mode", "teacher", "--teacher-guidance", "0", "0"], "requires --mode student"),
        (["--teacher-guidance", "-1", "64"], "nonnegative"),
        (["--teacher-guidance", "32", "-1"], "nonnegative"),
        (["--teacher-guidance", "32", "0"], "positive decay"),
        (["--teacher-guidance", "32", "64", "--iterations", "96"], "after teacher guidance"),
        (["--teacher-guidance", "32", "64", "--iterations", "95"], "after teacher guidance"),
    ],
)
def test_invalid_guidance_fails_before_scaling_or_physics(monkeypatch, flags, message):
    gate = Mock(side_effect=AssertionError("Invalid guidance reached scaling validation"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    monkeypatch.setattr("sys.argv", ["train", "--mode", "student", "--checkpoint", "unused.pt", *flags])
    with pytest.raises(ValueError, match=message):
        main()
    gate.assert_not_called()


def test_cli_defaults_and_finite_fresh_schedules():
    assert parser().parse_args([]).teacher_guidance is None
    for schedule, iterations in (([32, 64], 192), ([0, 0], 1), ([0, 64], 65)):
        args = parser().parse_args(
            ["--mode", "student", "--teacher-guidance", *map(str, schedule), "--iterations", str(iterations)]
        )
        assert args.teacher_guidance == schedule
        validate_student_guidance(args.mode, args.teacher_guidance, args.iterations)
    # An omitted flag may resume part of an existing schedule; do not invent a
    # requirement that an intentionally short resumed run completes its decay.
    validate_student_guidance("student", None, 1)


@pytest.mark.parametrize("arguments", [["32"], ["32", "1.5"], ["32", "64", "96"]])
def test_cli_requires_exactly_two_integer_guidance_counts(arguments):
    with pytest.raises(SystemExit):
        parser().parse_args(["--teacher-guidance", *arguments])


@pytest.mark.parametrize("schedule", [[32, 64], [0, 0], [0, 64]])
def test_explicit_guidance_cannot_restart_or_disable_primary_student_resume(schedule):
    with pytest.raises(ValueError, match="cannot reset a resumed student"):
        validate_guidance_checkpoint(schedule, {"mode": "student"})
    validate_guidance_checkpoint(schedule, {"mode": "teacher"})
    validate_guidance_checkpoint(None, {"mode": "student"})


def test_resumed_student_schedule_guard_runs_before_physics(monkeypatch):
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *args, **kwargs: {"device": "cuda:0", "solver_fingerprint": "test", "runtime_identity": {}},
    )
    monkeypatch.setattr(
        "isaaclab_suturebot.checkpoints.validate_checkpoint", lambda *args, **kwargs: {"mode": "student"}
    )
    launch = Mock(side_effect=AssertionError("Guidance resume mismatch launched physics"))
    monkeypatch.setattr("isaaclab.app.launch_simulation", launch)
    monkeypatch.setattr(
        "sys.argv",
        ["train", "--mode", "student", "--checkpoint", "resume.pt", "--teacher-guidance", "32", "64"],
    )
    with pytest.raises(ValueError, match="cannot reset a resumed student"):
        main()
    launch.assert_not_called()


def test_actual_runner_inference_uses_only_images_even_during_full_teacher_guidance(monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runner, obs = make_runner("stereo", 42)
        runner.alg.configure_guidance(32, 64)
        assert runner.alg.teacher_fraction == 1.0
        teacher = Mock(side_effect=AssertionError("Teacher used during student deployment"))
        guided_act = Mock(side_effect=AssertionError("Training action blending used during deployment"))
        monkeypatch.setattr(runner.alg.teacher, "forward", teacher)
        monkeypatch.setattr(runner.alg, "act", guided_act)
        policy = runner.get_inference_policy(device="cpu")
        with torch.inference_mode():
            expected = policy(obs)
            # Omit privileged and command groups completely, not merely zeros.
            actual = policy(obs.select("stereo_rgb"))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.isfinite(actual).all() and actual.shape == (2, 6)
        teacher.assert_not_called()
        guided_act.assert_not_called()
    finally:
        torch.set_num_threads(previous_threads)
