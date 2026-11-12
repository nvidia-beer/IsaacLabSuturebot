"""CPU tests of explicit student-weight transfer; no physical success claims."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from rsl_rl.runners import DistillationRunner
from tensordict import TensorDict

from isaaclab_suturebot.checkpoints import (
    checkpoint_metadata,
    stereo_observation_metadata,
    validate_checkpoint,
    validate_student_camera,
)
from isaaclab_suturebot.student_initialization import (
    configure_student_initialization,
    load_student_initial_weights,
    validate_student_initial_checkpoint,
)
from isaaclab_suturebot.tasks.agents import runner_config, student_config
from isaaclab_suturebot.train import main, parser


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def metadata():
    camera = stereo_observation_metadata(
        {
            "camera_order": ["left", "right"],
            "width": 48,
            "height": 32,
            "optical_convention": "opengl",
            "poses_camera_to_world_xyzw": [[0, 0, 0, 0, 0, 0, 1], [0.006, 0, 0, 0, 0, 0, 1]],
            "intrinsics": [[[100, 0, 24], [0, 100, 16], [0, 0, 1]]] * 2,
            "opencv_distortion": [[0] * 12, [0] * 12],
            "world_from_recording": None,
        },
        2,
    )
    return {
        "mode": "student",
        "stage": "approach",
        "solver_fingerprint": "test-physics",
        "camera_source": "auto",
        "camera": camera,
        "student_inputs": "stereo",
        "teacher_action_history": True,
        "environment_configuration": {"teacher_action_history": True, "camera_distance_scale": 0.73},
        "runtime_identity": {
            "physical_configuration": {"substeps": 4},
            "assets": {"test-asset": "same"},
            "dependencies": {"test-dependency": "same"},
        },
    }


def validate(path, metadata, **overrides):
    options = {
        "mode": "student",
        "teacher_metadata": {"mode": "teacher", "stage": "exit", "teacher_action_history": False},
        "solver_fingerprint": metadata["solver_fingerprint"],
        "runtime_identity": metadata["runtime_identity"],
        "camera_source": "auto",
        "student_inputs": metadata["student_inputs"],
    }
    options.update(overrides)
    return validate_student_initial_checkpoint(path, **options)


def save_minimal(path, metadata):
    torch.save({"infos": metadata, "student_state_dict": {}, "teacher_state_dict": {}}, path)


def make_runner(inputs, seed):
    torch.manual_seed(seed)
    values = torch.randn(2, 43)
    obs = TensorDict(
        {"teacher_state": values, "stereo_rgb": torch.rand(2, 12, 32, 48), "proprioception": torch.randn(2, 17)},
        batch_size=[2],
    )
    cfg = student_config(inputs)
    cfg.num_steps_per_env = 1
    env = SimpleNamespace(get_observations=lambda: obs, num_envs=2, num_actions=6, cfg={}, device="cpu")
    return DistillationRunner(env, runner_config(cfg), log_dir=None, device="cpu"), obs


@pytest.mark.parametrize("inputs", ["stereo", "stereo-command"])
def test_real_distillation_load_transfers_only_student_and_its_normalizer(tmp_path, metadata, inputs):
    metadata["student_inputs"] = inputs
    old, old_obs = make_runner(inputs, 21)
    old.alg.student.update_normalization(old_obs) if inputs == "stereo-command" else None
    old.alg.teacher.update_normalization(old_obs)
    old.alg.optimizer.zero_grad()
    old.alg.student(old_obs).square().mean().backward()
    old.alg.optimizer.step()
    assert old.alg.optimizer.state
    payload = old.alg.save()
    payload.update(iter=37, infos=metadata)
    source = tmp_path / "prior_student.pt"
    torch.save(payload, source)
    validated = validate(source, metadata)

    current, current_obs = make_runner(inputs, 73)
    current.alg.teacher.update_normalization(current_obs)
    teacher = tmp_path / "new_teacher.pt"
    teacher_metadata = {"mode": "teacher", "stage": "exit", "teacher_action_history": False}
    torch.save({"actor_state_dict": current.alg.teacher.state_dict(), "iter": 125, "infos": teacher_metadata}, teacher)
    current.load(str(teacher), map_location="cpu")
    teacher_before = {key: value.clone() for key, value in current.alg.teacher.state_dict().items()}
    optimizer_before = copy.deepcopy(current.alg.optimizer.state_dict())
    load_student_initial_weights(current, source, validated)

    assert current.current_learning_iteration == 0
    assert current.alg.teacher_loaded
    assert current.alg.optimizer.state_dict() == optimizer_before
    assert not current.alg.optimizer.state
    for name, value in old.alg.student.state_dict().items():
        torch.testing.assert_close(current.alg.student.state_dict()[name], value, rtol=0, atol=0)
    for name, value in teacher_before.items():
        torch.testing.assert_close(current.alg.teacher.state_dict()[name], value, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(current.alg.student(current_obs), old.alg.student(current_obs), rtol=0, atol=0)
    assert any(not torch.equal(teacher_before[name], value) for name, value in old.alg.teacher.state_dict().items())


def test_explicit_transfer_does_not_relax_generic_stage_validation(tmp_path, metadata):
    source = tmp_path / "student.pt"
    save_minimal(source, metadata)
    assert validate(source, metadata)["stage"] == "approach"
    with pytest.raises(ValueError, match="stage"):
        validate_checkpoint(source, stage="exit", controller="student", solver_fingerprint="test-physics")


@pytest.mark.parametrize(
    "mode, primary", [("teacher", {"mode": "teacher"}), ("student", {"mode": "student"}), ("student", None)]
)
def test_requires_student_mode_and_a_separate_primary_teacher(tmp_path, metadata, mode, primary):
    with pytest.raises(ValueError, match="requires"):
        validate(tmp_path / "not-read.pt", metadata, mode=mode, teacher_metadata=primary)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"solver_fingerprint": "different"}, "physics sources"),
        (
            {"runtime_identity": {"physical_configuration": {}, "assets": {}, "dependencies": {}}},
            "physical_configuration",
        ),
        ({"camera_source": "recording"}, "camera source"),
        ({"student_inputs": "stereo-command"}, "input contract"),
    ],
)
def test_mismatched_physics_camera_source_and_inputs_rejected(tmp_path, metadata, change, match):
    source = tmp_path / "student.pt"
    save_minimal(source, metadata)
    with pytest.raises(ValueError, match=match):
        validate(source, metadata, **change)


def test_student_camera_is_restored_but_teacher_mask_comes_only_from_new_teacher(metadata):
    cfg = SimpleNamespace(
        image_width=192, image_height=144, stereo_history=1, camera_distance_scale=1, teacher_action_history=True
    )
    configure_student_initialization(cfg, {"mode": "teacher", "teacher_action_history": False}, metadata)
    assert (cfg.image_width, cfg.image_height, cfg.stereo_history, cfg.camera_distance_scale) == (48, 32, 2, 0.73)
    assert cfg.teacher_action_history is False
    validate_student_camera(metadata, metadata["camera"])
    changed = copy.deepcopy(metadata["camera"])
    changed["intrinsics"][0][0][0] += 0.1
    with pytest.raises(ValueError, match="intrinsics"):
        validate_student_camera(metadata, changed)
    configure_student_initialization(
        cfg, {"mode": "teacher", "teacher_action_history": False}, metadata, image_size=(96, 64)
    )
    with pytest.raises(ValueError, match="width"):
        validate_student_camera(metadata, {**metadata["camera"], "width": cfg.image_width})


@pytest.mark.parametrize("mutate_during_load", [False, True])
def test_file_identity_is_checked_before_and_after_loading(tmp_path, metadata, mutate_during_load):
    source = tmp_path / "student.pt"
    save_minimal(source, metadata)
    validated = checkpoint_metadata(source)
    runner = SimpleNamespace(
        alg=SimpleNamespace(teacher_loaded=True, optimizer=SimpleNamespace(state={})),
        current_learning_iteration=0,
        device="cpu",
    )
    runner.load = Mock(side_effect=lambda *args, **kwargs: source.write_bytes(source.read_bytes() + b"changed"))
    if not mutate_during_load:
        source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed after validation"):
        load_student_initial_weights(runner, source, validated)
    assert runner.load.call_count == int(mutate_during_load)


@pytest.mark.parametrize(
    "iteration, optimizer_state, teacher_loaded", [(5, {}, True), (0, {1: {}}, True), (0, {}, False)]
)
def test_transfer_rejects_nonfresh_or_uninitialized_runner(iteration, optimizer_state, teacher_loaded):
    runner = SimpleNamespace(
        alg=SimpleNamespace(teacher_loaded=teacher_loaded, optimizer=SimpleNamespace(state=optimizer_state)),
        current_learning_iteration=iteration,
    )
    with pytest.raises(ValueError):
        load_student_initial_weights(runner, "not-read.pt", {"mode": "student"})


def test_new_cli_option_is_opt_in_and_teacher_mode_rejected_before_gate(monkeypatch):
    assert parser().parse_args([]).student_initial_checkpoint is None
    monkeypatch.setattr("sys.argv", ["train", "--mode", "teacher", "--student-initial-checkpoint", "student.pt"])
    with pytest.raises(SystemExit, match="requires --mode student"):
        main()
