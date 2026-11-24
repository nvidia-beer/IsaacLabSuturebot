"""Changed scene pixels must not silently change a saved student's observation contract."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from isaaclab_suturebot.checkpoints import (
    configure_camera,
    configure_render_appearance,
    render_appearance_contract,
    stereo_observation_metadata,
    validate_student_camera,
)


def config():
    return SimpleNamespace(
        render_appearance="surgical", image_width=192, image_height=144, stereo_history=2, camera_distance_scale=0.65
    )


def camera():
    return {
        "camera_order": ["left", "right"],
        "width": 192,
        "height": 144,
        "optical_convention": "opengl",
        "poses_camera_to_world_xyzw": [[0, 0, 0, 0, 0, 0, 1], [0.006, 0, 0, 0, 0, 0, 1]],
        "intrinsics": [[[100, 0, 96], [0, 100, 72], [0, 0, 1]]] * 2,
        "opencv_distortion": [[0] * 12, [0] * 12],
        "world_from_recording": None,
    }


def test_fresh_runs_and_teacher_to_student_default_to_surgical():
    for metadata in (None, {"mode": "teacher", "environment_configuration": {"render_appearance": "minimal"}}):
        cfg = config()
        configure_camera(cfg, metadata)
        assert cfg.render_appearance == "surgical"
        configure_render_appearance(cfg, metadata, appearance="minimal")
        assert cfg.render_appearance == "minimal"


def test_legacy_student_restores_minimal_without_changing_its_recorded_camera():
    raw = camera()
    metadata = {"mode": "student", "camera": deepcopy(raw), "environment_configuration": {"stereo_history": 2}}
    cfg = config()
    configure_camera(cfg, metadata)
    assert cfg.render_appearance == "minimal"
    assert cfg.camera_distance_scale == 1.0
    actual = stereo_observation_metadata(raw, 2, appearance={"mode": "minimal", "version": 1})
    validate_student_camera(metadata, actual)
    assert metadata["camera"] == raw
    for key, value in raw.items():
        assert actual[key] == value
    with pytest.raises(ValueError, match="render appearance"):
        configure_render_appearance(cfg, metadata, appearance="surgical")
    changed = stereo_observation_metadata(raw, 2, appearance={"mode": "surgical", "version": 1})
    with pytest.raises(ValueError, match="render appearance"):
        validate_student_camera(metadata, changed)


def test_new_student_restores_versioned_appearance_and_rejects_changed_pixels():
    appearance = {"mode": "surgical", "version": 1}
    actual = stereo_observation_metadata(camera(), 2, appearance=appearance)
    metadata = {
        "mode": "student",
        "camera": deepcopy(actual),
        "environment_configuration": {"render_appearance": "surgical"},
    }
    cfg = config()
    cfg.render_appearance = "minimal"
    configure_camera(cfg, metadata)
    assert cfg.render_appearance == "surgical"
    validate_student_camera(metadata, actual)
    for changed in ({"mode": "minimal", "version": 1}, {"mode": "surgical", "version": 2}):
        with pytest.raises(ValueError, match="[Rr]ender appearance"):
            validate_student_camera(metadata, {**actual, "render_appearance": changed})
    appearance["version"] = 2
    assert actual["render_appearance"]["version"] == 1  # Metadata owns an immutable snapshot.


@pytest.mark.parametrize(
    "appearance", [None, "minimal", {"mode": "other", "version": 1}, {"mode": "minimal", "version": True}]
)
def test_malformed_explicit_appearance_is_not_treated_as_a_legacy_checkpoint(appearance):
    with pytest.raises(ValueError, match="[Rr]ender appearance"):
        render_appearance_contract({"mode": "student", "camera": {"render_appearance": appearance}})


def test_inconsistent_camera_and_environment_appearance_rejected_before_rendering():
    with pytest.raises(ValueError, match="conflicts"):
        configure_camera(
            config(),
            {"mode": "student", "camera": camera(), "environment_configuration": {"render_appearance": "surgical"}},
        )


def test_prior_student_warm_start_restores_appearance_without_inheriting_its_teacher_mask():
    from isaaclab_suturebot.student_initialization import configure_student_initialization

    cfg = config()
    cfg.teacher_action_history = True
    configure_student_initialization(
        cfg,
        {"mode": "teacher", "teacher_action_history": False},
        {"mode": "student", "camera": camera(), "teacher_action_history": True},
    )
    assert cfg.render_appearance == "minimal"
    assert cfg.teacher_action_history is False


def test_environment_forwards_appearance_to_renderer_and_retains_cached_pixels(monkeypatch):
    from isaaclab_suturebot.tasks.env import SutureEnv

    calls = []
    pixels = object()

    def renderer(geometry, count, **kwargs):
        calls.append((geometry, count, kwargs))
        return SimpleNamespace(render=lambda snapshots: pixels)

    monkeypatch.setattr("isaaclab_suturebot.tasks.env.StereoRenderer", renderer)
    cfg = config()
    cfg.camera_source = "auto"
    scene = SimpleNamespace(
        renderer=None, cfg=cfg, geometry={"example": True}, num_envs=8, device="cpu", snapshots=[], _stereo_cache=None
    )
    assert SutureEnv.stereo_images(scene) is pixels
    assert SutureEnv.stereo_images(scene) is pixels
    assert len(calls) == 1 and calls[0][2]["appearance"] == "surgical"


def test_cli_mode_is_optional_so_existing_commands_restore_checkpoints():
    from isaaclab_suturebot.play import parser as play_parser
    from isaaclab_suturebot.train import parser as train_parser

    for parser, required in ((play_parser(), ["--checkpoint", "student.pt"]), (train_parser(), [])):
        assert parser.parse_args(required).render_appearance is None
        assert parser.parse_args([*required, "--render-appearance", "minimal"]).render_appearance == "minimal"


def test_explicit_legacy_student_mode_mismatch_fails_checkpoint_preflight(tmp_path):
    import torch

    from isaaclab_suturebot.checkpoints import validate_checkpoint

    path = tmp_path / "old_student.pt"
    torch.save(
        {
            "infos": {"mode": "student", "stage": "exit", "solver_fingerprint": "same"},
            "student_state_dict": {},
            "teacher_state_dict": {},
        },
        path,
    )
    args = {"stage": "exit", "controller": "student_evaluation", "solver_fingerprint": "same"}
    validate_checkpoint(path, **args, render_appearance="minimal")
    with pytest.raises(ValueError, match="render appearance"):
        validate_checkpoint(path, **args, render_appearance="surgical")
