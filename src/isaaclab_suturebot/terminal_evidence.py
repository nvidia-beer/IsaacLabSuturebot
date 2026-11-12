"""Report terminal measurements; this module never decides task completion."""

from __future__ import annotations

import numpy as np


def _finite_scalar(value):
    value = float(value)
    return value if np.isfinite(value) else None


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
