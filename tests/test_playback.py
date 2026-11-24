"""CPU checks for bounded inspection; these tests do not open a GL window."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from isaaclab_suturebot.play import main, parser, validate_options
from isaaclab_suturebot.playback import (
    InspectionControls,
    fit_inspection_camera,
    inspection_points,
    run_inspection,
    save_inspection_screenshot,
)


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--num-envs", "8"], "exactly one world"),
        (["--steps", "0"], "positive"),
        (["--episode-seconds", "nan"], "finite"),
        (["--screenshot", "image.jpg"], ".png"),
    ],
)
def test_bad_options_fail_before_gate(monkeypatch, flags, message):
    gate = Mock(side_effect=AssertionError("Invalid inspection options reached the physics gate"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    monkeypatch.setattr("sys.argv", ["play", "--checkpoint", "student.pt", *flags])
    with pytest.raises(ValueError, match=message):
        main()
    gate.assert_not_called()


def test_default_one_episode_and_reset_distribution():
    args = parser().parse_args(["--checkpoint", "student.pt"])
    assert args.num_envs == 1 and args.steps is None
    assert validate_options(args) == 0
    assert args.episode_seconds == 12


def test_missing_display_fails_without_launching_workers(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr("sys.argv", ["play", "--checkpoint", "student.pt"])
    gate = Mock(side_effect=AssertionError("Missing display reached the gate"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    with pytest.raises(RuntimeError, match="desktop session"):
        main()
    gate.assert_not_called()


@pytest.mark.parametrize("width,height", [(1280, 720), (720, 1280)])
def test_camera_fits_all_points_beyond_native_near_and_orbit_limits(width, height):
    points = np.random.default_rng(12).uniform([-0.05, -0.02, -0.01], [0.08, 0.03, 0.04], (200, 3))
    eye, target = map(np.asarray, fit_inspection_camera(points, width=width, height=height))
    back = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    depth = -(points - eye) @ back
    vertical_tan = 15.2908 / 24
    x = (points - eye) @ right / (depth * vertical_tan * width / height)
    y = (points - eye) @ up / (depth * vertical_tan)
    assert np.linalg.norm(eye - target) > 0.05
    assert depth.min() > 0.01
    assert max(np.abs(x).max(), np.abs(y).max()) < 1
    tiny_eye, tiny_target = map(np.asarray, fit_inspection_camera([[0, 0, 0]]))
    assert np.linalg.norm(tiny_eye - tiny_target) == pytest.approx(0.075)


def test_framing_includes_actual_state_and_full_extraction_sweep():
    geometry = {
        "needle_centerline": np.array([[0.5, 0, 0], [1, 0, 0]]),
        "needle_span": np.pi / 2,
        "insertion_plan": {
            "initial_angle": 0,
            "finish_angle": np.pi / 2,
            "radial": np.array([1, 0, 0]),
            "tangent": np.array([0, 1, 0]),
            "axis": np.array([0, 0, 1]),
            "local_basis": np.eye(3),
            "arc_center_local": np.zeros(3),
            "center": np.zeros(3),
        },
    }
    snapshot = {"needle_pose": [0, 0, 3, 0, 0, 0, 1], "tissue_positions": np.array([[0, 0, -2]])}
    points = inspection_points(geometry, snapshot, "extract")
    assert points[:, 0].min() == pytest.approx(-1)
    assert points[:, 2].min() == -2 and points[:, 2].max() == 3
    assert inspection_points(geometry, snapshot, "exit")[:, 0].min() >= -1e-12
    np.testing.assert_array_equal(geometry["needle_centerline"], [[0.5, 0, 0], [1, 0, 0]])


def test_manual_reset_controls_are_hidden_and_injected_requests_discarded():
    viewer = InspectionControls()
    viewer._paused_training = False
    viewer._reset_requested = True
    imgui = SimpleNamespace(button=Mock(return_value=True), text=Mock())
    viewer._render_training_controls(imgui)
    assert viewer._paused_training is True
    assert imgui.button.call_args_list[0].args == ("Pause Simulation",)
    assert imgui.button.call_count == 1  # No Reset Episode button.
    assert viewer.is_reset_requested() is False
    assert viewer.consume_reset_request() is False
    assert viewer._reset_requested is False


@pytest.mark.parametrize(
    "bound, terminal_at, close_at, expected",
    [(5, 2, 100, (2, "first_episode_finished")), (3, 100, 100, (3, "step_bound")), (5, 100, 1, (1, "window_closed"))],
)
def test_loop_stops_without_extra_policy_actions(bound, terminal_at, close_at, expected):
    calls = []
    base = SimpleNamespace(num_envs=1, sim=SimpleNamespace(is_running=lambda: len(calls) < close_at))
    obs = {"stereo_rgb": torch.zeros(1, 12, 4, 4)}
    policy = Mock(return_value=torch.zeros(1, 6))

    def step(action):
        calls.append(action)
        assert not torch.is_grad_enabled()
        return obs, torch.zeros(1), torch.tensor([len(calls) == terminal_at]), {}

    env = SimpleNamespace(unwrapped=base, step=step)
    result = run_inspection(env, policy, obs, steps=bound)
    assert (result["control_steps"], result["stop_reason"]) == expected
    assert policy.call_count == expected[0]


def test_screenshot_reads_native_framebuffer_and_handles_closed_window(tmp_path):
    pixels = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    visualizer = SimpleNamespace(is_running=lambda: True, render_rgb_array=Mock(return_value=pixels))
    output = tmp_path / "viewport.png"
    assert save_inspection_screenshot(visualizer, output)
    np.testing.assert_array_equal(np.asarray(Image.open(output)), pixels)
    visualizer.is_running = lambda: False
    assert not save_inspection_screenshot(visualizer, tmp_path / "closed.png")
    assert visualizer.render_rgb_array.call_count == 1


@pytest.mark.parametrize("failure", [None, "camera", "load", "step"])
def test_main_restores_contract_and_closes_worker_on_each_failure(monkeypatch, failure):
    monkeypatch.setenv("DISPLAY", ":mock")
    gate = {"device": "cpu", "solver_fingerprint": "fixture", "runtime_identity": {"test": True}}
    metadata = {
        "mode": "student",
        "stage": "exit",
        "teacher_action_history": False,
        "validated_checkpoint_sha256": "a" * 64,
        "camera": {"width": 192, "height": 144, "stereo_history": 2},
        "environment_configuration": {"camera_distance_scale": 0.65},
    }
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", lambda *args, **kwargs: gate)
    validate = Mock(return_value=metadata)
    monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_checkpoint", validate)
    camera_check = Mock(side_effect=ValueError("camera failed") if failure == "camera" else None)
    monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_student_camera", camera_check)
    verify = Mock()
    monkeypatch.setattr("isaaclab_suturebot.student_initialization.verify_checkpoint_unchanged", verify)
    visualizer = SimpleNamespace(is_running=lambda: True)
    sim = SimpleNamespace(visualizers=[visualizer], set_camera_view=Mock(), render=Mock(), is_running=lambda: True)
    base = SimpleNamespace(
        num_envs=1,
        max_episode_length=8,
        sim=sim,
        close=Mock(),
        renderer=SimpleNamespace(
            camera=SimpleNamespace(metadata=lambda: {"width": 192, "height": 144}),
            appearance_metadata=lambda: {"mode": "minimal", "version": 1},
        ),
        geometry={"needle_centerline": np.array([[0, 0, 0], [0, 0, 0.01]])},
        snapshots=[{"needle_pose": [0, 0, 0, 0, 0, 0, 1], "tissue_positions": np.array([[0, 0, 0]])}],
    )
    base.unwrapped = base
    obs = {"stereo_rgb": torch.zeros(1, 12, 4, 4), "teacher_state": torch.full((1, 43), float("nan"))}
    base.get_observations = lambda: obs
    base.step = Mock(
        side_effect=RuntimeError("step failed") if failure == "step" else None,
        return_value=(obs, torch.zeros(1), torch.ones(1, dtype=torch.bool), {}),
    )
    captured = {}

    def launch(cfg, settings):
        captured.update(cfg=cfg, settings=settings)
        return nullcontext()

    monkeypatch.setattr("isaaclab.app.launch_simulation", launch)
    monkeypatch.setattr("isaaclab_suturebot.tasks.env.SutureEnv", lambda cfg: base)
    monkeypatch.setattr("isaaclab_rl.rsl_rl.RslRlVecEnvWrapper", lambda env, **kwargs: env)
    runner = SimpleNamespace(
        load=Mock(side_effect=RuntimeError("load failed") if failure == "load" else None),
        get_inference_policy=Mock(return_value=lambda observations: torch.zeros(1, 6)),
    )
    runner_factory = Mock(return_value=runner)
    monkeypatch.setattr("rsl_rl.runners.DistillationRunner", runner_factory)
    monkeypatch.setattr("sys.argv", ["play", "--checkpoint", "student.pt", "--device", "cpu", "--steps", "3"])
    if failure:
        with pytest.raises((ValueError, RuntimeError), match=f"{failure} failed"):
            main()
    else:
        main()
        assert verify.call_count == 2
        assert base.step.call_count == 1
        assert runner_factory.call_args.args[1]["obs_groups"]["student"] == ["stereo_rgb"]
    base.close.assert_called_once()
    assert validate.call_args.kwargs["controller"] == "student_evaluation"
    assert validate.call_args.kwargs["runtime_identity"] == gate["runtime_identity"]
    cfg = captured["cfg"]
    assert cfg.teacher_action_history is False and cfg.scene.num_envs == 1
    assert cfg.render_appearance == "minimal"
    assert (cfg.image_width, cfg.image_height, cfg.stereo_history, cfg.camera_distance_scale) == (192, 144, 2, 0.65)
    viewer = cfg.sim.visualizer_cfgs[0]
    assert viewer.class_type == "isaaclab_suturebot.play_visualizer:InspectionVisualizer"
    assert viewer.enable_picking is False and viewer.streaming_view is False
    assert viewer.world_spacing == (0, 0, 0)
