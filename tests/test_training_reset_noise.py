"""Explicit training reset perturbations share the evaluation contract."""

import json
from unittest.mock import Mock

import pytest

from isaaclab_suturebot.evaluate import evaluation_reset_position_noise
from isaaclab_suturebot.reset_options import reset_position_noise
from isaaclab_suturebot.train import main, parser


def test_training_and_evaluation_share_validation_and_unchanged_defaults():
    assert evaluation_reset_position_noise is reset_position_noise
    assert parser().parse_args([]).reset_position_noise is None
    for stage in ("approach", "insert", "exit", "extract"):
        assert reset_position_noise(stage) == (0.0007 if stage == "approach" else 0.0)


@pytest.mark.parametrize("requested", ["-0.0001", "nan", "inf"])
def test_bad_training_noise_fails_before_gate(monkeypatch, requested):
    gate = Mock(side_effect=AssertionError("Invalid reset noise reached physics validation"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    monkeypatch.setattr("sys.argv", ["train", f"--reset-position-noise={requested}"])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        main()
    gate.assert_not_called()


@pytest.mark.parametrize("mode", ["teacher", "student"])
@pytest.mark.parametrize(
    "stage, requested, expected",
    [("approach", None, 0.0007), ("exit", None, 0), ("exit", 0.0003, 0.0003), ("approach", 0, 0)],
)
def test_training_configuration_and_metadata_record_actual_reset_noise(
    monkeypatch, tmp_path, mode, stage, requested, expected
):
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *args, **kwargs: {"device": "cpu", "solver_fingerprint": "fixture", "runtime_identity": {}},
    )
    checkpoint = {
        "mode": "teacher",
        "teacher_action_history": False,
        # An explicit new distribution is intentional, including a loaded run.
        "environment_configuration": {"reset_position_noise_m": 0.0009},
    }
    monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_checkpoint", lambda *args, **kwargs: checkpoint)
    captured = {}

    class BeforePhysics(Exception):
        pass

    def capture(cfg, *args, **kwargs):
        captured["cfg"] = cfg
        raise BeforePhysics

    monkeypatch.setattr("isaaclab.app.launch_simulation", capture)
    flags = [] if requested is None else ["--reset-position-noise", str(requested)]
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            "--mode",
            mode,
            "--stage",
            stage,
            "--checkpoint",
            "teacher.pt",
            "--device",
            "cpu",
            "--output",
            str(tmp_path),
            *flags,
        ],
    )
    with pytest.raises(BeforePhysics):
        main()
    assert captured["cfg"].reset_position_noise_m == expected
    metadata = json.loads((tmp_path / "run.json").read_text())
    assert metadata["environment_configuration"]["reset_position_noise_m"] == expected
    assert metadata["source_checkpoint_metadata"]["environment_configuration"]["reset_position_noise_m"] == 0.0009
    if mode == "student":
        assert metadata["runner_configuration"]["obs_groups"]["student"] == ["stereo_rgb"]
        assert metadata["student_inputs"] == "stereo"
    assert captured["cfg"].teacher_action_history is False
