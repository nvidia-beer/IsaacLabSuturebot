"""CPU checks for live viewer controls, accepted state, and display framing."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "suturebot_view_scenes", Path(__file__).parents[1] / "scripts/view_scenes.py"
)
view_scenes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(view_scenes)


@pytest.mark.parametrize("substeps", [4, 2])
def test_single_scene_is_the_default_and_needs_no_scaling_report(substeps, tmp_path, monkeypatch):
    from isaaclab_suturebot import scaling

    flags = [] if substeps == 4 else ["--substeps", str(substeps)]
    args = view_scenes.parser().parse_args(["--gate", str(tmp_path / "missing.json"), *flags])
    assert args.num_envs == 1
    assert args.substeps == substeps
    check = Mock(side_effect=ValueError("No scaling report"))
    monkeypatch.setattr(scaling, "validate_gate", check)
    view_scenes.validate_options(args)
    view_scenes.validate_viewer_gate(args, object())
    check.assert_not_called()


def test_parallel_viewer_requires_the_existing_scaling_validation(tmp_path, monkeypatch):
    from isaaclab_suturebot import scaling

    args = view_scenes.parser().parse_args(["--num-envs", "8", "--gate", str(tmp_path / "scaling.json")])
    config = object()
    check = Mock(side_effect=ValueError("Physics fingerprint changed"))
    monkeypatch.setattr(scaling, "validate_gate", check)
    with pytest.raises(ValueError, match="Physics fingerprint changed"):
        view_scenes.validate_viewer_gate(args, config)
    check.assert_called_once_with(args.gate, num_envs=8, config=config)


@pytest.mark.parametrize("substeps", [2, 4])
def test_selected_substeps_reach_worker_configuration_and_gate(substeps, tmp_path, monkeypatch):
    from isaaclab_suturebot import scaling

    args = view_scenes.parser().parse_args(
        ["--num-envs", "8", "--device", "cpu", "--substeps", str(substeps), "--gate", str(tmp_path / "gate.json")]
    )
    view_scenes.validate_options(args)
    config = view_scenes.scene_config(args)
    assert config.substeps == substeps
    assert config.frame_dt == 1 / 60
    assert config.control_mode == "physical_grasp"
    check = Mock()
    monkeypatch.setattr(scaling, "validate_gate", check)
    view_scenes.validate_viewer_gate(args, config)
    check.assert_called_once_with(args.gate, num_envs=8, config=config)


@pytest.mark.parametrize("substeps", ["0", "-1"])
def test_viewer_rejects_nonpositive_substeps(substeps):
    args = view_scenes.parser().parse_args(["--substeps", substeps])
    with pytest.raises(ValueError, match="Substeps must be positive"):
        view_scenes.validate_options(args)


def test_viewer_rejects_fractional_substeps():
    with pytest.raises(SystemExit):
        view_scenes.parser().parse_args(["--substeps", "2.5"])


@pytest.mark.parametrize(
    "flags, expected", [([], 0.0005), (["--lift-height", "0"], 0.0), (["--lift-height", "0.002"], 0.002)]
)
def test_viewer_lift_default_and_limits_reach_the_shared_controller(flags, expected, monkeypatch):
    from isaaclab_suturebot import procedural

    args = view_scenes.parser().parse_args(flags)
    view_scenes.validate_options(args)
    geometry, config = object(), object()
    construct = Mock()
    monkeypatch.setattr(procedural, "ProceduralGraspController", construct)
    assert view_scenes.make_controller(args, geometry, config) is construct.return_value
    construct.assert_called_once_with(geometry, config, speed=0.003, settle_seconds=0.5, lift_height=expected)


@pytest.mark.parametrize("height", ["-0.0001", "0.002001", "nan", "inf", "-inf"])
def test_viewer_rejects_invalid_lift_heights(height):
    args = view_scenes.parser().parse_args([f"--lift-height={height}"])
    with pytest.raises(ValueError, match="Lift height"):
        view_scenes.validate_options(args)


def test_legacy_viewer_options_disable_lift_and_hold_never_builds_a_controller(monkeypatch):
    from isaaclab_suturebot import procedural

    args = view_scenes.parser().parse_args([])
    del args.lift_height
    view_scenes.validate_options(args)
    construct = Mock()
    monkeypatch.setattr(procedural, "ProceduralGraspController", construct)
    view_scenes.make_controller(args, "geometry", "config")
    assert construct.call_args.kwargs["lift_height"] == 0.0
    construct.reset_mock()
    args.controller = "hold"
    assert view_scenes.make_controller(args, "geometry", "config") is None
    construct.assert_not_called()


def snapshots(time=0.0, count=8):
    return [
        {
            "diagnostics": {"physical_time_s": time, "status": "approach", "task_status": "running"},
            "tissue_positions": np.zeros((2, 3)),
            "needle_pose": np.array([0, 0, 0, 0, 0, 0, 1.0]),
        }
        for _ in range(count)
    ]


class Viewer:
    """A finite UI event schedule with the same one-call should_step contract."""

    def __init__(self, decisions, *, reset_after_frame=None, close_after_frame=None):
        self.decisions = decisions
        self.reset_after_frame = reset_after_frame
        self.close_after_frame = close_after_frame
        self.frame = 0
        self.in_frame_end = False
        self.step_checks = []
        self.frame_times = []
        self.logged_states = []
        self.pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        self.get_frame = Mock(side_effect=self.capture)

    def set_reset_callback(self, callback):
        self.reset_callback = callback

    def is_running(self):
        return self.frame < len(self.decisions) and (
            self.close_after_frame is None or self.frame < self.close_after_frame
        )

    def should_step(self):
        assert self.frame not in self.step_checks, "Single-step requests must be consumed only once per frame"
        self.step_checks.append(self.frame)
        return self.decisions[self.frame]

    def begin_frame(self, time):
        self.frame_times.append(time)

    def log_state(self, state):
        self.logged_states.append(state)

    def end_frame(self):
        self.in_frame_end = True
        if self.frame == self.reset_after_frame:
            self.reset_callback()
        self.frame += 1
        self.in_frame_end = False

    def capture(self, *, render_ui):
        assert self.frame > 0 and self.is_running(), "Readback needs a displayed frame and a live GL context"
        assert render_ui is False
        return SimpleNamespace(numpy=lambda: self.pixels)


class Pool:
    def __init__(self, viewer, *, next_failure=None):
        self.viewer = viewer
        self.num_envs = 8
        self.config = SimpleNamespace(action_dimension=7)
        self.actions = []
        self.time = 0.0
        self.reset_count = 0
        self.next_failure = next_failure

    def step(self, actions):
        assert not self.viewer.in_frame_end
        self.actions.append(actions.copy())
        self.time += 0.1
        result = snapshots(self.time)
        if self.next_failure:
            result[3]["diagnostics"].update(self.next_failure)
        return result

    def reset(self):
        assert not self.viewer.in_frame_end, "Worker resets must run after the rendering callback returns"
        self.reset_count += 1
        self.time = 0.0
        return snapshots()


def test_paused_ui_remains_live_and_single_step_advances_only_once():
    viewer = Viewer([False, True, False, True, False])
    pool, scene, state = Pool(viewer), SimpleNamespace(update=Mock()), object()
    result = view_scenes.run_viewer(viewer, pool, scene, state, snapshots())
    assert result["control_steps"] == 2
    assert viewer.frame == 5
    assert viewer.step_checks == list(range(5))
    assert viewer.frame_times == pytest.approx([0, 0.1, 0.1, 0.2, 0.2])
    assert viewer.logged_states == [state] * 5
    assert scene.update.call_count == 2
    for actions in pool.actions:
        np.testing.assert_array_equal(actions, np.zeros((8, 7)))


def test_reset_is_deferred_outside_render_callback_and_works_while_paused():
    viewer = Viewer([True, False, False], reset_after_frame=0)
    pool, scene = Pool(viewer), SimpleNamespace(update=Mock())
    result = view_scenes.run_viewer(viewer, pool, scene, object(), snapshots())
    assert pool.reset_count == 1
    assert len(pool.actions) == 1
    assert scene.update.call_count == 2  # Accepted physics step, then accepted reset state.
    assert viewer.frame_times == pytest.approx([0.1, 0, 0])
    assert result["control_steps"] == 1
    assert result["physical_time_s"] == [0.0] * 8


def test_procedural_controller_sends_commands_only_on_physics_steps():
    viewer = Viewer([False, True, False, True])
    pool, scene = Pool(viewer), SimpleNamespace(update=Mock())
    commands = np.tile([0.1, 0.2, 0, 0, 0, -0.1, 0], (8, 1)).astype(np.float32)
    controller = Mock(return_value=commands)
    controller.report.return_value = [{"env_id": 0, "phase": "inserting", "reason": ""}]
    result = view_scenes.run_viewer(viewer, pool, scene, object(), snapshots(), controller=controller)
    assert controller.call_count == len(pool.actions) == result["control_steps"] == 2
    assert [call.args[0][0]["diagnostics"]["physical_time_s"] for call in controller.call_args_list] == [0, 0.1]
    for actions in pool.actions:
        np.testing.assert_array_equal(actions, commands)
    assert result["procedural"] == controller.report.return_value


@pytest.mark.parametrize(
    "failure",
    [{"failure_reason": "inverted FEM"}, {"task_status": "failed"}, {"status": "failed"}],
)
def test_failed_worker_state_never_reaches_renderer(failure):
    viewer = Viewer([True])
    pool, scene = Pool(viewer, next_failure=failure), SimpleNamespace(update=Mock())
    with pytest.raises(RuntimeError, match="Scene 3 failed"):
        view_scenes.run_viewer(viewer, pool, scene, object(), snapshots())
    scene.update.assert_not_called()
    assert viewer.frame_times == []
    assert viewer.logged_states == []


@pytest.mark.parametrize("field", ["tissue_positions", "needle_pose"])
def test_nonfinite_state_is_rejected_before_scene_update(field):
    observations = snapshots()
    observations[0][field].flat[0] = np.nan
    scene = SimpleNamespace(update=Mock())
    with pytest.raises(ValueError, match="nonfinite"):
        view_scenes.update_scene(scene, object(), observations)
    scene.update.assert_not_called()


def test_bounded_capture_saves_final_displayed_frame_without_extra_step(tmp_path):
    viewer = Viewer([True] * 5)
    pool, scene = Pool(viewer), SimpleNamespace(update=Mock())
    image_path = tmp_path / "nested" / "viewport.png"
    result = view_scenes.run_viewer(viewer, pool, scene, object(), snapshots(), steps=2, screenshot=image_path)
    assert result["control_steps"] == 2
    assert len(pool.actions) == viewer.frame == 2
    viewer.get_frame.assert_called_once_with(render_ui=False)
    with Image.open(image_path) as image:
        np.testing.assert_array_equal(np.asarray(image), viewer.pixels)


@pytest.mark.parametrize("close_after", [1, 2])
def test_window_close_avoids_readback_from_destroyed_context(tmp_path, close_after):
    viewer = Viewer([True] * 5, close_after_frame=close_after)
    pool, scene = Pool(viewer), SimpleNamespace(update=Mock())
    image_path = tmp_path / "viewport.png"
    result = view_scenes.run_viewer(viewer, pool, scene, object(), snapshots(), steps=2, screenshot=image_path)
    assert result["control_steps"] == close_after
    assert viewer.frame == close_after
    viewer.get_frame.assert_not_called()
    assert not image_path.exists()


def framing_scene():
    def mesh(name, vertices):
        return SimpleNamespace(name=name, vertices=np.asarray(vertices, dtype=float))

    scene = SimpleNamespace(
        surface=SimpleNamespace(rest_positions=np.array([[-0.1, -0.1, 0], [0.1, 0.1, 0.1]])),
        needle_body=0,
        needle=SimpleNamespace(meshes=[mesh("needle", [[0, 0, 0], [0.01, 0, 0]])]),
        assets=[
            SimpleNamespace(meshes=[mesh("shaft", [[2, 0, 0]]), mesh("jaw1", [[0, 0, 0]]), mesh("jaw2", [[2, 0, 0]])])
        ],
    )
    geometry = {"grippers": [{"palm_body_index": 1, "jaw_body_indices": [2, 3]}]}
    poses = np.array(
        [[-6, 0, 0.5, 0, 0, 0, 1], [1, 2, 3, 0, 0, 2**-0.5, 2**-0.5], [0, 0, 8, 0, 0, 0, 1], [7, 0, 0, 0, 0, 0, 1]],
        dtype=float,
    )
    observation = {
        "rigid_body_poses": poses,
        "tissue_positions": np.array([[0, 0, 0]]),
        "thread_positions": np.array([[0, -3, 0.3]]),
    }
    return scene, geometry, observation


def test_framing_includes_rotated_cad_independent_jaws_thread_and_world_offsets():
    scene, geometry, observation = framing_scene()
    poses_before = observation["rigid_body_poses"].copy()
    offsets = np.array([[0, 0, 0], [20, -10, 0]])
    points = view_scenes.framing_points(scene, geometry, [observation, observation], offsets)
    assert points.shape == (16, 3)
    for world in range(2):
        local = points[world * 8 : (world + 1) * 8] - offsets[world]
        # Needle: xmin=-6; rotated shaft: ymax=4; independent jaws: xmax=9,zmax=8.
        # Thread: ymin=-3; support surface beneath the tissue: zmin=-0.003.
        np.testing.assert_allclose(local.min(0), [-6, -3, -0.003])
        np.testing.assert_allclose(local.max(0), [9, 4, 8])
        assert any(np.allclose(point, [-6, 4, 8]) for point in local)  # Mixed bounding-box corner.
    np.testing.assert_array_equal(observation["rigid_body_poses"], poses_before)


def test_framing_uses_articulated_component_frames_instead_of_zero_pose_assets():
    scene, geometry, observation = framing_scene()
    # Only actual component-local geometry is valid after wrist articulation.
    scene.tool_parts = [
        [
            (1, SimpleNamespace(vertices=np.array([[0, -10, 0]], dtype=float))),
            (2, SimpleNamespace(vertices=np.array([[0, 0, 3]], dtype=float))),
            (3, SimpleNamespace(vertices=np.array([[1, 0, 0]], dtype=float))),
        ]
    ]
    scene.assets = None  # Legacy zero-pose CAD must not participate in these bounds.
    points = view_scenes.framing_points(scene, geometry, [observation], np.zeros((1, 3)))
    # Rotated shaft reaches x=11, wrist z=11, independent jaw x=8.
    np.testing.assert_allclose(points.min(0), [-6, -3, -0.003])
    np.testing.assert_allclose(points.max(0), [11, 2, 11])


def test_framing_includes_fixed_trocar_markers():
    scene, geometry, observation = framing_scene()
    geometry["grippers"][0]["trocar_pose"] = [20, 30, 40, 0, 0, 0, 1]
    points = view_scenes.framing_points(scene, geometry, [observation], np.zeros((1, 3)))
    np.testing.assert_allclose(points.max(0), np.array([20, 30, 40]) + 0.008)


def test_framing_includes_full_pad_beyond_active_fem_region():
    scene, geometry, observation = framing_scene()
    scene.surface.rest_positions = np.array([[0, 0, 0], [20, 30, 40]], dtype=float)
    points = view_scenes.framing_points(scene, geometry, [observation], np.array([[0, 0, 0]]))
    np.testing.assert_allclose(points.max(0), [20, 30, 40])


def test_display_particle_offsets_are_reapplied_after_step_and_reset_without_changing_physics():
    class Buffer:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32, copy=True)
            self.reads = self.uploads = 0

        def numpy(self):
            self.reads += 1
            return self.values

        def assign(self, values):
            self.uploads += 1
            self.values = np.array(values, dtype=np.float32, copy=True)

    viewer = Viewer([True, False, True], reset_after_frame=0)
    pool = Pool(viewer)
    initial = snapshots()
    produced = [initial]
    original_step, original_reset = pool.step, pool.reset

    def step(actions):
        observations = original_step(actions)
        produced.append(observations)
        return observations

    def reset():
        observations = original_reset()
        produced.append(observations)
        return observations

    pool.step, pool.reset = step, reset
    state = SimpleNamespace(particle_q=Buffer(np.empty((16, 3))), body_q=Buffer(np.empty((8, 7))))

    def update(state, observations, positions, poses, *, particle_offsets=None):
        particles = positions.reshape(-1, 3)
        if particle_offsets is not None:
            particles = particles + particle_offsets
        state.particle_q.assign(particles)
        state.body_q.assign(poses)

    scene = SimpleNamespace(update=update)
    offsets = np.repeat(np.column_stack((np.arange(8) * 0.45, np.zeros((8, 2)))), 2, axis=0).astype(np.float32)
    view_scenes.update_scene(scene, state, initial, particle_offsets=offsets)
    assert state.particle_q.uploads == 1 and state.particle_q.reads == 0
    displayed = []
    viewer.log_state = lambda state: displayed.append((state.particle_q.numpy().copy(), state.body_q.numpy().copy()))
    result = view_scenes.run_viewer(viewer, pool, scene, state, initial, particle_offsets=offsets)
    assert result["control_steps"] == 2 and pool.reset_count == 1
    assert state.particle_q.uploads == 4  # Initial state, two steps and reset.
    assert state.particle_q.reads == 3  # Only the test's simulated display reads.
    assert len(displayed) == 3
    for particles, bodies in displayed:
        np.testing.assert_allclose(particles, offsets)  # No accumulation, including the reset frame.
        np.testing.assert_array_equal(bodies, np.tile([0, 0, 0, 0, 0, 0, 1], (8, 1)))
    for observations in produced:
        for observation in observations:
            np.testing.assert_array_equal(observation["tissue_positions"], np.zeros((2, 3)))
            np.testing.assert_array_equal(observation["needle_pose"], [0, 0, 0, 0, 0, 0, 1])
