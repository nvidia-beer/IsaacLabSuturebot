"""CPU checks for explicit replay training and its nonresumable image buffers."""

from __future__ import annotations

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from isaaclab_suturebot.checkpoints import checkpoint_metadata
from isaaclab_suturebot.student_initialization import validate_student_initial_checkpoint
from isaaclab_suturebot.tasks.agents import runner_config, student_config
from isaaclab_suturebot.train import (
    configure_replay_algorithm,
    main,
    parser,
    validate_replay_training_checkpoint,
)


def test_replay_is_opt_in_and_teacher_flag_fails_before_gate(monkeypatch):
    assert parser().parse_args([]).replay_distillation is False
    assert parser().parse_args(["--replay-distillation"]).replay_distillation is True
    gate = Mock(side_effect=AssertionError("Teacher replay reached the physical gate"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    monkeypatch.setattr("sys.argv", ["train", "--mode", "teacher", "--replay-distillation"])
    with pytest.raises(ValueError, match="requires --mode student"):
        main()
    gate.assert_not_called()


@pytest.mark.parametrize("inputs", ["stereo", "stereo-command"])
def test_replay_configuration_survives_actual_isaac_rsl_serialization(inputs):
    cfg = student_config(inputs)
    ordinary = runner_config(cfg)
    configure_replay_algorithm(cfg, enabled=False, seed=117)
    assert runner_config(cfg) == ordinary
    configure_replay_algorithm(cfg, enabled=True, seed=117)
    serialized = json.loads(json.dumps(runner_config(cfg)))
    ordinary_json = json.loads(json.dumps(ordinary))
    assert serialized["obs_groups"] == ordinary_json["obs_groups"]
    assert serialized["student"] == ordinary_json["student"]
    assert serialized["teacher"] == ordinary_json["teacher"]
    assert serialized["algorithm"] == {
        **ordinary["algorithm"],
        "class_name": "isaaclab_suturebot.replay_distillation:ReplayTeacherDistillation",
        "replay_expert_capacity": 2048,
        "replay_recent_capacity": 2048,
        "replay_batches": 32,
        "replay_batch_size": 32,
        "replay_seed": 117,
    }
    # Configuration changes must not leak into subsequent ordinary runs.
    assert runner_config(student_config(inputs)) == ordinary


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "identity",
    [
        {"validated_replay_distillation_payload": True},
        {"replay_distillation": {}},
        {"replay_distillation": None},
        {
            "runner_configuration": {
                "algorithm": {"class_name": "isaaclab_suturebot.replay_distillation:ReplayTeacherDistillation"}
            }
        },
    ],
)
def test_any_recorded_replay_identity_rejects_primary_resume_even_without_flag(enabled, identity):
    with pytest.raises(ValueError, match="omitted image buffers"):
        validate_replay_training_checkpoint("student", enabled, {"mode": "student", **identity})


def test_ordinary_student_resume_remains_allowed_but_cannot_silently_enable_replay():
    metadata = {"mode": "student", "validated_replay_distillation_payload": False}
    validate_replay_training_checkpoint("student", False, metadata)
    with pytest.raises(ValueError, match="primary teacher checkpoint"):
        validate_replay_training_checkpoint("student", True, metadata)


@pytest.mark.parametrize("payload_marker", [None, False, {}])
@pytest.mark.parametrize("sidecar_declaration", [{}, {"validated_replay_distillation_payload": False}])
def test_actual_payload_marker_overrides_missing_or_denied_sidecar_marker(
    tmp_path, payload_marker, sidecar_declaration
):
    path = tmp_path / "model_25.pt"
    torch.save(
        {
            "infos": None,
            "student_state_dict": {},
            "teacher_state_dict": {},
            "replay_distillation": payload_marker,
        },
        path,
    )
    (tmp_path / "run.json").write_text(json.dumps({"mode": "student", "stage": "exit", **sidecar_declaration}))
    validated = checkpoint_metadata(path)
    assert validated["validated_replay_distillation_payload"] is True
    with pytest.raises(ValueError, match="omitted image buffers"):
        validate_replay_training_checkpoint("student", False, validated)


@pytest.mark.parametrize("enabled", [False, True])
def test_primary_replay_checkpoint_is_rejected_before_simulation(monkeypatch, enabled):
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *args, **kwargs: {"device": "cuda:0", "solver_fingerprint": "test", "runtime_identity": {}},
    )
    monkeypatch.setattr(
        "isaaclab_suturebot.checkpoints.validate_checkpoint",
        lambda *args, **kwargs: {"mode": "student", "validated_replay_distillation_payload": True},
    )
    launch = Mock(side_effect=AssertionError("Replay resume launched physical workers"))
    monkeypatch.setattr("isaaclab.app.launch_simulation", launch)
    flags = ["--replay-distillation"] if enabled else []
    monkeypatch.setattr("sys.argv", ["train", "--mode", "student", "--checkpoint", "replay.pt", *flags])
    with pytest.raises(ValueError, match="omitted image buffers"):
        main()
    launch.assert_not_called()


def test_fresh_primary_teacher_allows_explicit_prior_replay_student_weights(tmp_path):
    teacher = {"mode": "teacher", "stage": "exit"}
    prior = {
        "mode": "student",
        "stage": "approach",
        "solver_fingerprint": "same-physics",
        "camera_source": "auto",
        "student_inputs": "stereo",
        "runtime_identity": {"physical_configuration": {}, "assets": {}, "dependencies": {}},
    }
    path = tmp_path / "prior_student.pt"
    torch.save({"infos": prior, "student_state_dict": {}, "teacher_state_dict": {}, "replay_distillation": {}}, path)
    validate_replay_training_checkpoint("student", True, teacher)
    validated = validate_student_initial_checkpoint(
        path,
        mode="student",
        teacher_metadata=teacher,
        solver_fingerprint=prior["solver_fingerprint"],
        runtime_identity=prior["runtime_identity"],
        camera_source="auto",
        student_inputs="stereo",
    )
    assert validated["mode"] == "student" and validated["stage"] == "approach"
    assert validated["validated_replay_distillation_payload"] is True


@pytest.mark.parametrize("outcome", ["complete", "interrupt", "error"])
def test_training_lifecycle_records_latest_replay_progress_in_checkpoints_and_sidecar(tmp_path, monkeypatch, outcome):
    """Exercise main's real finalizers with fake CPU physics/learning boundaries."""
    progress = {"updates": 0}
    algorithm = SimpleNamespace(
        student=object(),
        configure_guidance=Mock(),
        guidance_metadata=lambda: {"completed_updates": progress["updates"], "teacher_fraction": 0.0},
        replay_metadata=lambda: {"completed_updates": progress["updates"], "image_buffers_saved": False},
    )
    runner = SimpleNamespace(
        alg=algorithm,
        current_learning_iteration=0,
        logger=SimpleNamespace(tot_timesteps=0),
        load=Mock(),
    )

    def learn(*args, **kwargs):
        progress["updates"] = 3
        runner.current_learning_iteration = 2
        runner.logger.tot_timesteps = 6
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "error":
            raise RuntimeError("test worker failure")

    runner.learn = learn
    saved = {}
    runner.save = lambda path, infos: saved.update({str(path): copy.deepcopy(infos)})
    environment = SimpleNamespace(
        renderer=SimpleNamespace(
            camera=SimpleNamespace(metadata=lambda: {}),
            appearance_metadata=lambda: {"mode": "surgical", "version": 1},
        ),
        close=Mock(),
    )
    environment.unwrapped = environment
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *args, **kwargs: {"device": "cpu", "solver_fingerprint": "test", "runtime_identity": {}},
    )
    monkeypatch.setattr(
        "isaaclab_suturebot.checkpoints.validate_checkpoint", lambda *args, **kwargs: {"mode": "teacher"}
    )
    monkeypatch.setattr("isaaclab.app.launch_simulation", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr("isaaclab_suturebot.tasks.env.SutureEnv", lambda cfg: environment)
    monkeypatch.setattr("isaaclab_rl.rsl_rl.RslRlVecEnvWrapper", lambda env, **kwargs: env)
    monkeypatch.setattr("rsl_rl.runners.DistillationRunner", lambda *args, **kwargs: runner)
    monkeypatch.setattr("isaaclab_suturebot.training_options.apply_exploration_options", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            "--mode",
            "student",
            "--device",
            "cpu",
            "--num-envs",
            "2",
            "--steps-per-env",
            "1",
            "--iterations",
            "3",
            "--checkpoint",
            "teacher.pt",
            "--replay-distillation",
            "--teacher-guidance",
            "1",
            "1",
            "--output",
            str(tmp_path),
        ],
    )
    if outcome == "complete":
        main()
    else:
        with pytest.raises(KeyboardInterrupt if outcome == "interrupt" else RuntimeError):
            main()
    metadata = json.loads((tmp_path / "run.json").read_text())
    assert metadata["replay_distillation"] == {"completed_updates": 3, "image_buffers_saved": False}
    assert metadata["teacher_guidance"] == {"completed_updates": 3, "teacher_fraction": 0.0}
    assert metadata["training_completed"] is (outcome == "complete")
    assert metadata["runner_configuration"]["algorithm"]["replay_seed"] == 42
    if outcome == "error":
        assert not saved
    else:
        name = "model_final.pt" if outcome == "complete" else "model_interrupted.pt"
        embedded = saved[str(tmp_path / name)]
        assert embedded["replay_distillation"] == metadata["replay_distillation"]
        if outcome == "interrupt":
            assert embedded["iterations_completed_this_run"] is None
            assert embedded["iterations_logged_this_run"] == 3
        else:
            assert embedded["iterations_completed_this_run"] == 3
    environment.close.assert_called_once()
