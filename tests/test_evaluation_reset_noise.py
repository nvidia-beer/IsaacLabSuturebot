"""Evaluation-only reset perturbations preserve the student's observation contract."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from isaaclab_suturebot.evaluate import evaluation_report, evaluation_reset_position_noise, main


@pytest.mark.parametrize("stage, expected", [("approach", 0.0007), ("insert", 0), ("exit", 0), ("extract", 0)])
def test_omitted_noise_preserves_stage_default(stage, expected):
    assert evaluation_reset_position_noise(stage) == expected


@pytest.mark.parametrize("requested", [0, 0.0001, 0.0003])
def test_explicit_zero_and_positive_noise_override_each_stage(requested):
    for stage in ("approach", "insert", "exit", "extract"):
        assert evaluation_reset_position_noise(stage, requested) == requested


@pytest.mark.parametrize("requested", [-1, float("nan"), float("inf"), -float("inf"), True])
def test_invalid_noise_is_rejected(requested):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        evaluation_reset_position_noise("exit", requested)


@pytest.mark.parametrize("requested", ["-0.0001", "nan", "inf"])
def test_bad_cli_noise_is_rejected_before_checkpoint_or_physical_gate(monkeypatch, requested):
    gate = Mock(side_effect=AssertionError("Invalid reset noise reached the gate"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    monkeypatch.setattr("sys.argv", ["evaluate", f"--reset-position-noise={requested}"])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        main()
    gate.assert_not_called()


def test_student_launch_receives_actual_noise_without_changing_privileged_state_contract(monkeypatch, tmp_path):
    gate = {"device": "cuda:0", "solver_fingerprint": "fixture", "runtime_identity": {}}
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", lambda *args, **kwargs: gate)
    checkpoint = {
        "mode": "student",
        "stage": "exit",
        "teacher_action_history": False,
        "camera": {"width": 192, "height": 144, "stereo_history": 2},
        "environment_configuration": {"camera_distance_scale": 0.65},
    }
    validate = Mock(return_value=checkpoint)
    monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_checkpoint", validate)
    captured = {}

    class BeforePhysics(Exception):
        pass

    def capture(cfg, *args, **kwargs):
        captured["cfg"] = cfg
        raise BeforePhysics

    monkeypatch.setattr("isaaclab.app.launch_simulation", capture)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--controller",
            "student",
            "--stage",
            "exit",
            "--checkpoint",
            "student.pt",
            "--reset-position-noise",
            "0.0003",
            "--output",
            str(tmp_path / "eval.json"),
        ],
    )
    with pytest.raises(BeforePhysics):
        main()
    cfg = captured["cfg"]
    assert cfg.reset_position_noise_m == 0.0003
    assert cfg.teacher_action_history is False
    assert cfg.stereo is True and cfg.stereo_history == 2
    assert (cfg.image_width, cfg.image_height, cfg.camera_distance_scale) == (192, 144, 0.65)
    assert validate.call_args.kwargs["student_inputs"] == "stereo"
    assert validate.call_args.kwargs["controller"] == "student_evaluation"
    # Existing report provenance records the actual environment initialization.
    args = SimpleNamespace(
        controller="student",
        stage="exit",
        checkpoint=tmp_path / "student.pt",
        seed=123,
        num_envs=1,
        gate=tmp_path / "gate.json",
        camera_source="auto",
        stereo_ablation="none",
        student_inputs="stereo",
    )
    report = evaluation_report(
        args=args,
        gate=gate,
        checkpoint_info=checkpoint,
        environment_config={"stereo": True, "reset_position_noise_m": cfg.reset_position_noise_m},
        runner_config={"obs_groups": {"student": ["stereo_rgb"]}},
        camera={},
        results=[None],
        wall_seconds=0,
    )
    assert report["environment_configuration"]["reset_position_noise_m"] == 0.0003
    assert report["runner_configuration"]["obs_groups"]["student"] == ["stereo_rgb"]
    assert report["student_inputs"] == "stereo"
