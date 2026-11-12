"""CPU geometry contracts, not evidence of contact stability or physical success."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from isaaclab_suturebot.feedback_reference import FeedbackReferenceController, FeedbackReferenceParameters
from isaaclab_suturebot.reference import ReferenceController, pose_at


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
        "exit_angle": 0.882,
        "finish_angle": 1.05,
    }
    geometry = {"insertion_plan": plan, "needle_span": 2.375, "ready_pose": pose_at(plan, plan["initial_angle"])}
    config = SimpleNamespace(frame_dt=1 / 60, translation_step=0.0001, rotation_step=0.01)
    return geometry, config


def snapshot(geometry, angle=None):
    plan = geometry["insertion_plan"]
    pose = pose_at(plan, plan["initial_angle"] if angle is None else angle)
    return {"needle_pose": pose.copy(), "target_pose": pose.copy()}


def test_canonical_start_advances_without_clock_or_velocity_and_is_stateless():
    geometry, config = fixture()
    controller = FeedbackReferenceController(geometry, config)
    item = snapshot(geometry)
    original = deepcopy(item)
    before = controller([item])
    assert controller.decision(item)["desired_phase_rad"] > geometry["insertion_plan"]["initial_angle"]
    assert np.linalg.norm(before) > 0
    controller([snapshot(geometry, 0.7)])
    item["diagnostics"] = {"physical_time_s": np.nan, "interaction_events": "ignored"}
    np.testing.assert_array_equal(controller([item]), before)
    for key in original:
        np.testing.assert_array_equal(item[key], original[key])


@pytest.mark.parametrize("time_s", [0.0, 0.02, 0.13, 0.3, 0.49, 0.5, 0.9, 2.0])
def test_nominal_on_arc_commands_match_existing_successful_reference_ramp(time_s):
    from newton_solver_suturebot.examples._needle_insertion_drive import ramp_distance

    geometry, config = fixture()
    plan = geometry["insertion_plan"]
    angle = plan["initial_angle"] + ramp_distance(time_s, 0.003) / plan["radius"]
    item = snapshot(geometry, angle)
    item["diagnostics"] = {"physical_time_s": time_s}
    expected = ReferenceController(geometry, config)([item])
    actual = FeedbackReferenceController(geometry, config)([item])
    np.testing.assert_allclose(actual, expected, atol=3e-5)


def test_reset_translation_recovers_before_phase_progress_and_does_not_mutate_state():
    geometry, config = fixture()
    controller = FeedbackReferenceController(geometry, config)
    item = snapshot(geometry)
    offset = np.array([0.0003, -0.0002, 0.00025])
    item["needle_pose"][:3] += offset
    item["target_pose"][:3] += offset
    decision = controller.decision(item)
    assert decision["recovery_gate"] == 0
    assert decision["desired_phase_rad"] == pytest.approx(geometry["insertion_plan"]["initial_angle"], abs=1e-7)
    actions = controller([item])[0]
    assert np.dot(actions[:3], offset) < 0
    np.testing.assert_allclose(decision["target_pose"], geometry["ready_pose"], atol=1e-7)
    # This is an ideal kinematic command integrator used only to check recovery
    # signs and release of the gate; it is deliberately not a physical rollout.
    for _ in range(6):
        action = controller([item])[0]
        item["target_pose"][:3] += action[:3] * config.translation_step
        rotvec = action[3:] * config.rotation_step
        angle = np.linalg.norm(rotvec)
        if angle:
            item["target_pose"][3:] = np.asarray(
                wp.quat_from_axis_angle(wp.vec3(*(rotvec / angle)), float(angle)) * wp.quat(*item["target_pose"][3:])
            )
        item["needle_pose"] = item["target_pose"].copy()
    assert controller.decision(item)["recovery_gate"] == 1
    assert controller.decision(item)["desired_phase_rad"] > geometry["insertion_plan"]["initial_angle"]


def test_recovery_gate_smoothly_attenuates_advance_and_corrects_off_axis_rotation():
    geometry, config = fixture()
    controller = FeedbackReferenceController(geometry, config)
    item = snapshot(geometry, 0.5)
    item["needle_pose"][:3] += [0, 0, 0.0000625]
    item["target_pose"] = item["needle_pose"].copy()
    decision = controller.decision(item)
    assert decision["recovery_gate"] == pytest.approx(0.5)
    expected = 0.5 + 0.5 * controller.nominal_advance(0.5)
    assert decision["desired_phase_rad"] == pytest.approx(expected, abs=1e-7)
    item = snapshot(geometry, 0.5)
    item["needle_pose"][3:] = np.asarray(
        wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.05) * wp.quat(*item["needle_pose"][3:])
    )
    item["target_pose"] = item["needle_pose"].copy()
    decision = controller.decision(item)
    assert decision["recovery_gate"] == 0
    assert decision["orientation_error_rad"] > 0.01
    assert abs(controller([item])[0, 3]) > 0.1


def test_stalled_needle_holds_existing_on_arc_command_instead_of_advancing_forever():
    geometry, config = fixture()
    controller = FeedbackReferenceController(geometry, config)
    item = snapshot(geometry, 0.3)
    item["target_pose"] = pose_at(geometry["insertion_plan"], 0.33)
    decision = controller.decision(item)
    assert decision["servo_lag_gate"] == 0
    assert decision["recovery_gate"] == 1
    assert decision["desired_phase_rad"] == pytest.approx(0.33, abs=1e-7)
    np.testing.assert_allclose(controller([item]), 0, atol=1e-5)


def test_lookahead_caps_new_target_and_command_displacement_cannot_hide_behind_phase():
    geometry, config = fixture()
    params = FeedbackReferenceParameters(max_lookahead_m=0.00001)
    controller = FeedbackReferenceController(geometry, config, parameters=params)
    item = snapshot(geometry, 0.5)
    decision = controller.decision(item)
    assert decision["desired_phase_rad"] - 0.5 == pytest.approx(params.max_lookahead_m / controller.radius, abs=1e-7)
    item["target_pose"][:3] += [0, 0, 0.0003]
    decision = controller.decision(item)
    assert decision["recovery_gate"] == 0
    assert decision["desired_phase_rad"] == pytest.approx(0.5, abs=1e-7)
    assert controller([item])[0, 2] < 0


def test_extraction_unwraps_beyond_pi_and_holds_tail_clearance_endpoint():
    geometry, config = fixture()
    controller = FeedbackReferenceController(geometry, config, stage="extract")
    for angle in (3.0, np.pi - 0.001, np.pi + 0.001, 3.3):
        item = snapshot(geometry, angle)
        assert controller.phase(item["needle_pose"]) == pytest.approx(angle, abs=1e-7)
        assert controller.decision(item)["desired_phase_rad"] > angle
        sign_flipped = deepcopy(item)
        sign_flipped["needle_pose"][3:] *= -1
        sign_flipped["target_pose"][3:] *= -1
        np.testing.assert_allclose(controller([item]), controller([sign_flipped]), atol=1e-5)
    item = snapshot(geometry, controller.finish_angle)
    np.testing.assert_allclose(controller([item]), 0, atol=1e-5)


def test_phase_projection_handles_general_world_and_local_bases():
    geometry, config = fixture()
    plan = geometry["insertion_plan"]
    world = np.asarray(wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.7))).reshape(3, 3)
    local = np.asarray(wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -0.4))).reshape(3, 3)
    for key in ("radial", "tangent", "axis"):
        plan[key] = world @ plan[key]
    plan["local_basis"] = local
    geometry["ready_pose"] = pose_at(plan, plan["initial_angle"])
    controller = FeedbackReferenceController(geometry, config, stage="extract")
    for angle in (-0.2, 0.0, 0.3, 3.2):
        assert controller.phase(pose_at(plan, angle)) == pytest.approx(angle, abs=2e-7)


@pytest.mark.parametrize("stage", ["approach", "insert", "exit", "extract"])
def test_stage_contract_and_batch_order_finite_actions(stage):
    geometry, config = fixture()
    controller = FeedbackReferenceController(geometry, config, stage=stage)
    items = [snapshot(geometry, angle) for angle in (0.0, 0.4)]
    items[1]["needle_pose"][:3] += [0.03, -0.04, 0.02]
    items[1]["target_pose"][:3] += [0.03, -0.04, 0.02]
    actions = controller(items)
    assert actions.shape == (2, 6) and actions.dtype == np.float32
    assert np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1
    np.testing.assert_array_equal(controller(items[::-1]), actions[::-1])
    assert controller([]).shape == (0, 6)
    if stage == "approach":
        np.testing.assert_allclose(controller.decision(items[0])["target_pose"], geometry["ready_pose"], atol=2e-8)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0, -1])
def test_invalid_tunables_and_rate_limits_rejected(invalid):
    with pytest.raises(ValueError):
        FeedbackReferenceParameters(speed_m_s=invalid)
    geometry, config = fixture()
    config.rotation_step = invalid
    with pytest.raises(ValueError):
        FeedbackReferenceController(geometry, config)


def test_invalid_state_geometry_and_ambiguous_revolutions_fail_explicitly():
    geometry, config = fixture()
    with pytest.raises(ValueError):
        FeedbackReferenceController(geometry, config, stage="knot")
    with pytest.raises(ValueError):
        replace(FeedbackReferenceParameters(), recovery_position_stop_m=0.00001)
    controller = FeedbackReferenceController(geometry, config)
    for key in ("needle_pose", "target_pose"):
        for malformed in ([0] * 6, [0] * 7, [np.nan] * 7):
            item = snapshot(geometry)
            item[key] = malformed
            with pytest.raises(ValueError):
                controller([item])
    item = snapshot(geometry)
    item["needle_pose"][3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2))
    with pytest.raises(ValueError, match="radial projection"):
        controller([item])
    geometry["insertion_plan"]["finish_angle"] = 8
    with pytest.raises(ValueError, match="one revolution"):
        FeedbackReferenceController(geometry, config)
    geometry, config = fixture()
    geometry["insertion_plan"]["local_basis"][0, 0] = 2
    with pytest.raises(ValueError, match="orthonormal"):
        FeedbackReferenceController(geometry, config)
