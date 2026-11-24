"""CPU command/lifecycle contracts; physical contact success needs a real rollout."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from isaaclab_suturebot.procedural import ProceduralGraspController, gripper_target
from isaaclab_suturebot.reference import pose_at


def test_procedure_imports_share_the_canonical_controller_and_grasp_transform():
    from newton_solver_suturebot.examples import _grasp_procedure

    assert ProceduralGraspController is _grasp_procedure.ProceduralGraspController
    assert gripper_target is _grasp_procedure.gripper_target


def fixture():
    radius = 0.00945
    plan = {
        "center": np.array([0.03, -0.04, 0.01]),
        "radial": np.array([1.0, 0.0, 0.0]),
        "tangent": np.array([0.0, 1.0, 0.0]),
        "axis": np.array([0.0, 0.0, 1.0]),
        "local_basis": np.eye(3),
        "arc_center_local": np.array([-radius, 0.0, 0.0]),
        "radius": radius,
        "initial_angle": -0.2,
        "finish_angle": 1.05,
    }
    config = SimpleNamespace(
        control_mode="physical_grasp", frame_dt=1 / 60, translation_step=0.0001, rotation_step=0.01, jaw_step_rad=0.02
    )
    return {"control_mode": "physical_grasp", "insertion_plan": plan}, config


def snapshot(geometry, *, env_id=0, time=0, reset=0, contact=True):
    relative = np.r_[[0.001, 0.006, -0.002], np.asarray(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.7))]
    pose = pose_at(geometry["insertion_plan"], geometry["insertion_plan"]["initial_angle"])
    return {
        "env_id": env_id,
        "reset_count": reset,
        "diagnostics": {"physical_time_s": time, "entry_count": 0, "exit_count": 0},
        "needle_pose": pose.copy(),
        "needle_relative_pose": relative,
        "gripper_target_pose": gripper_target(pose, relative),
        "jaw_contact_count": np.full(2, int(contact)),
        "jaw_contact_normal_force_n": np.full(2, 0.2 if contact else 0),
        "jaw_target_rad": np.zeros(2),
    }


def test_grasp_transform_solves_full_rigid_pose_with_nontrivial_rotation():
    needle = np.r_[[0.03, -0.05, 0.07], np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 1.2))]
    grasp = np.r_[[0.004, 0.007, -0.002], np.asarray(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), -0.8))]
    palm = gripper_target(needle, grasp)
    reconstructed = np.asarray(wp.transform_multiply(wp.transform(*palm), wp.transform(*grasp)))
    np.testing.assert_allclose(reconstructed, needle, atol=1e-7)


def test_settles_and_closes_jaws_then_produces_bounded_seven_actions_without_mutating_snapshots():
    geometry, config = fixture()
    controller = ProceduralGraspController(geometry, config)
    item = snapshot(geometry)
    item["jaw_target_rad"] = np.array([0.3, -0.3])
    original = deepcopy(item)
    np.testing.assert_array_equal(controller([item]), [[0, 0, 0, 0, 0, 0, -1]])
    for name, value in original.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(item[name], value)
        else:
            assert item[name] == value
    item["diagnostics"]["physical_time_s"] = 0.5
    controller([item])
    item["diagnostics"]["physical_time_s"] = 0.75
    actions = controller([item])
    assert actions.shape == (1, 7) and np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1
    assert np.linalg.norm(actions[0, :6]) > 0
    assert controller.report()[0]["commanded_angle_rad"] > geometry["insertion_plan"]["initial_angle"]


def test_grasp_loss_holds_progress_then_stops_until_only_affected_world_resets():
    geometry, config = fixture()
    controller = ProceduralGraspController(geometry, config, settle_seconds=0)
    items = [snapshot(geometry, env_id=index) for index in range(2)]
    controller(items)
    for item in items:
        item["diagnostics"]["physical_time_s"] = 0.1
    controller(items)
    before = controller.report()[0]["commanded_angle_rad"]
    items[0]["jaw_contact_count"][:] = 0
    for item in items:
        item["diagnostics"]["physical_time_s"] = 0.2
    actions = controller(items)
    np.testing.assert_array_equal(actions[0], 0)
    assert controller.report()[0]["commanded_angle_rad"] == before
    for item in items:
        item["diagnostics"]["physical_time_s"] = 0.45
    controller(items)
    assert controller.report()[0]["phase"] == "stopped"
    assert controller.report()[1]["phase"] == "inserting"
    items[0]["jaw_contact_count"][:] = 1
    np.testing.assert_array_equal(controller(items)[0], 0)
    neighbor_angle = controller.report()[1]["commanded_angle_rad"]
    items[0] = snapshot(geometry, env_id=0, reset=1)
    controller(items)
    assert controller.report()[0]["phase"] == "inserting"
    assert controller.report()[0]["commanded_angle_rad"] == geometry["insertion_plan"]["initial_angle"]
    assert controller.report()[1]["commanded_angle_rad"] == neighbor_angle


def test_brief_contact_loss_resumes_without_jumping_over_lost_time():
    geometry, config = fixture()
    controller = ProceduralGraspController(geometry, config, settle_seconds=0)
    item = snapshot(geometry)
    controller([item])
    item["diagnostics"]["physical_time_s"] = 0.1
    controller([item])
    before = controller.report()[0]["commanded_angle_rad"]
    item["jaw_contact_count"][:] = 0
    item["diagnostics"]["physical_time_s"] = 0.15
    controller([item])
    item["jaw_contact_count"][:] = 1
    item["diagnostics"]["physical_time_s"] = 0.3
    controller([item])
    assert controller.report()[0]["commanded_angle_rad"] == before
    item["diagnostics"]["physical_time_s"] = 0.4
    controller([item])
    assert controller.report()[0]["commanded_angle_rad"] > before


def test_initial_grasp_timeout_and_solver_failure_stop_without_needle_commands():
    geometry, config = fixture()
    controller = ProceduralGraspController(geometry, config)
    item = snapshot(geometry, contact=False)
    controller([item])
    item["diagnostics"]["physical_time_s"] = 2.5
    np.testing.assert_array_equal(controller([item]), 0)
    assert "not established" in controller.report()[0]["reason"]
    item = snapshot(geometry, reset=1)
    item["diagnostics"]["failure_reason"] = "FEM failure"
    np.testing.assert_array_equal(controller([item]), 0)
    assert controller.report()[0]["reason"] == "FEM failure"


def test_slip_is_diagnostic_and_does_not_change_fixed_grasp_transform():
    geometry, config = fixture()
    controller = ProceduralGraspController(geometry, config, settle_seconds=0)
    item = snapshot(geometry)
    controller([item])
    item["diagnostics"]["physical_time_s"] = 0.2
    expected = controller([item])
    item["needle_relative_pose"][:3] += [0, 0, 0.004]
    item["needle_pose"][:3] += [0, 0, 0.004]
    actual = controller([item])
    np.testing.assert_array_equal(actual, expected)
    assert controller.report()[0]["relative_translation_m"] == pytest.approx(0.004)


def test_finishing_arc_does_not_invent_physical_entry_exit_or_success():
    geometry, config = fixture()
    controller = ProceduralGraspController(geometry, config, settle_seconds=0)
    item = snapshot(geometry)
    controller([item])
    item["diagnostics"]["physical_time_s"] = 30
    controller([item])
    report = controller.report()[0]
    assert report["phase"] == "holding" and report["commanded_arc_complete"]
    assert report["entry_count"] == report["exit_count"] == 0 and "success" not in report
    item["diagnostics"]["entry_count"], item["diagnostics"]["exit_count"] = 1, 1
    controller([item])
    assert controller.report()[0]["entry_count"] == controller.report()[0]["exit_count"] == 1


def test_rejects_wrong_control_mode_and_backward_clock_without_reset():
    geometry, config = fixture()
    config.control_mode = "free_needle"
    with pytest.raises(ValueError, match="physical_grasp"):
        ProceduralGraspController(geometry, config)
    config.control_mode = "physical_grasp"
    controller = ProceduralGraspController(geometry, config)
    item = snapshot(geometry, time=1)
    controller([item])
    item["diagnostics"]["physical_time_s"] = 0
    with pytest.raises(ValueError, match="backward"):
        controller([item])
