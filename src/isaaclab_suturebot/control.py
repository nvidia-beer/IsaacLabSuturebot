"""Versioned action/observation identity for separate physical control tasks.

A legacy policy directly servos the needle. A grasp policy servos the gripper
and its revolute jaws; the needle moves only through physical interaction.
"""

from __future__ import annotations

CONTROL_MODES = ("free_needle", "physical_grasp")
DEFAULT_CONTROL_MODE = "physical_grasp"
GRASP_OBSERVATION_FIELDS = {
    "gripper_pose": (7,),
    "gripper_velocity": (6,),
    "gripper_target_pose": (7,),
    "jaw_position_rad": (2,),
    "jaw_velocity_rad_s": (2,),
    "jaw_target_rad": (2,),
    "jaw_body_poses": (2, 7),
    "jaw_body_velocities": (2, 6),
    "jaw_contact_normal_force_n": (2,),
    "jaw_contact_count": (2,),
    "needle_relative_pose": (7,),
}


def validate_control_mode(mode):
    if mode not in CONTROL_MODES:
        raise ValueError(f"control_mode must be one of {CONTROL_MODES}")
    return mode


def action_dimension(mode):
    return 7 if validate_control_mode(mode) == "physical_grasp" else 6


def teacher_dimension(mode):
    return 72 if validate_control_mode(mode) == "physical_grasp" else 43


def proprioception_dimension(mode):
    return 20 if validate_control_mode(mode) == "physical_grasp" else 17


def previous_action_slice(mode):
    return slice(30, 30 + action_dimension(mode))


def control_contract(mode):
    """Portable identity; parameter scales remain bound by physical configuration."""
    validate_control_mode(mode)
    body = "gripper" if mode == "physical_grasp" else "needle"
    actions = [f"{body}_target_delta_{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")]
    if mode == "physical_grasp":
        actions.append("jaw_opening_delta")
    return {
        "schema_version": 1,
        "control_mode": mode,
        "action_dimension": len(actions),
        "action_names": actions,
        "action_bounds": [-1.0, 1.0],
        "rotation_frame": "world",
        "zero_action": "hold_all_actuator_targets",
        "teacher_observation_layout": f"{mode}_v1",
        "teacher_observation_dimension": teacher_dimension(mode),
        "proprioception_dimension": proprioception_dimension(mode),
        "previous_action_slice": [30, 30 + len(actions)],
        "needle_actuation": "contact_only" if mode == "physical_grasp" else "finite_cartesian_servo",
    }


def require_free_needle(geometry_or_mode, *, operation):
    """Reject legacy scripted controllers instead of padding their six actions."""
    if isinstance(geometry_or_mode, dict):
        config = geometry_or_mode.get("config", {})
        configured = (
            config.get("control_mode", "free_needle")
            if isinstance(config, dict)
            else getattr(config, "control_mode", "free_needle")
        )
        mode = geometry_or_mode.get("control_mode", configured)
        if "config" in geometry_or_mode and configured != mode:
            raise ValueError("Geometry control mode conflicts with its physical configuration")
    else:
        mode = geometry_or_mode
    if validate_control_mode(mode) != "free_needle":
        raise ValueError(
            f"{operation} supports only free_needle; a physical_grasp controller must use actual gripper/contact state"
        )
