"""Report terminal measurements; this module never decides task completion."""

from __future__ import annotations

import numpy as np


def _finite_scalar(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _finite_vector(value, size):
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    return array.tolist() if array.shape == (size,) and np.isfinite(array).all() else None


def terminal_evidence(observation, metrics, index):
    """Copy post-action values before a reset or another world's later steps.

    Missing or nonfinite diagnostics are JSON null, never a zero measurement.
    A null clearance also occurs when the task did not evaluate extraction.
    """
    velocity = np.asarray(observation["needle_velocity"], dtype=float)
    if velocity.shape != (6,):
        raise ValueError("Terminal needle velocity must contain three linear and three angular components")
    clearance = metrics.get("extraction_clearance_lower_bound_m")
    diagnostics = observation["diagnostics"]
    return {
        "extraction_clearance_lower_bound_m": None if clearance is None else _finite_scalar(clearance[index]),
        "linear_speed_m_s": _finite_scalar(np.linalg.norm(velocity[:3])),
        "angular_speed_rad_s": _finite_scalar(np.linalg.norm(velocity[3:])),
        "engaged_track_length_m": _finite_scalar(diagnostics.get("engaged_track_length_m", np.nan)),
        "status": diagnostics.get("status"),
    }


def terminal_snapshot(observation, metrics, index):
    """Detach small accepted-state measurements before native selective reset.

    Vectors are copied as JSON lists; missing/nonfinite vectors are null. No
    tissue mesh is copied and the online task clearance is not recomputed.
    """
    diagnostics = observation["diagnostics"]
    result = {
        "terminal_evidence": terminal_evidence(observation, metrics, index),
        "terminal_state": {
            "needle_pose_xyzw": _finite_vector(observation.get("needle_pose"), 7),
            "command_target_pose_xyzw": _finite_vector(observation.get("target_pose"), 7),
            "needle_velocity_world": _finite_vector(observation.get("needle_velocity"), 6),
            "physical_time_s": _finite_scalar(diagnostics.get("physical_time_s")),
            "failure_reason": diagnostics.get("failure_reason"),
        },
    }
    if "gripper_pose" in observation:
        state = result["terminal_state"]
        state["control_mode"] = "physical_grasp"
        state["command_target_body"] = "gripper"
        for key, size in (
            ("gripper_pose", 7),
            ("gripper_target_pose", 7),
            ("gripper_velocity", 6),
            ("jaw_position_rad", 2),
            ("jaw_velocity_rad_s", 2),
            ("jaw_target_rad", 2),
            ("jaw_contact_normal_force_n", 2),
            ("jaw_contact_count", 2),
            ("needle_relative_pose", 7),
        ):
            state[key] = _finite_vector(observation.get(key), size)
        for key in ("jaw_body_poses", "jaw_body_velocities", "rigid_body_poses", "rigid_body_velocities"):
            value = np.asarray(observation.get(key, []), dtype=float)
            state[key] = value.tolist() if value.ndim == 2 and value.size and np.isfinite(value).all() else None
    return result


def extraction_success_requirements(tolerance):
    """Describe the existing TaskProgress extract rule, without applying it.

    These reporting constants are regression-checked against the actual task.
    Angular speed is measured but has no threshold; no dwell is required.
    """
    return {
        "applies_to_stage": "extract",
        "accepted_entry_then_exit_required": True,
        "accepted_entry_error_m": {"operator": "<=", "limit": float(tolerance)},
        "accepted_exit_error_m": {"operator": "<=", "limit": float(tolerance)},
        "no_task_failure_required": True,
        "finite_state_and_nonnegative_engagement_required": True,
        "status": "outside",
        "engaged_track_length_m": {"operator": "<", "limit": 1e-5},
        "linear_speed_m_s": {"operator": "<", "limit": 0.01},
        "extraction_clearance_lower_bound_m": {"operator": ">", "limit": 0.0},
        "angular_speed_rad_s": None,
        "dwell_time_s": None,
    }
