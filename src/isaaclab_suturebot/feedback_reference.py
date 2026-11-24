"""Optional geometric feedback reference for the single entry/exit trajectory.

The canonical exit trajectory has passed eight-scene physical evaluation.
Large-disturbance recovery and extraction require separate validation; see
``docs/FEEDBACK_REFERENCE.md`` for the measured scope and noisy-rollout failures.

Unlike :mod:`isaaclab_suturebot.reference`, phase advancement depends on the
observed needle and commanded tool poses. No elapsed clock, previous call, or
interaction event selects the command. This remains a privileged geometric
reference, never a learned policy or a pose overwrite of the simulated needle.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from isaaclab_suturebot.reference import action_to, pose_at


@dataclass(frozen=True)
class FeedbackReferenceParameters:
    """Provisional SI-unit gains; validate new values in physical rollouts.

    ``speed_m_s`` and ``ramp_time_s`` reproduce the existing reference's nominal
    spatial speed profile. The ramp parameter is recovered from observed arc
    progress, rather than read from the simulation clock. The remaining values
    are recovery thresholds, not measured stability or safety guarantees.
    """

    speed_m_s: float = 0.003
    ramp_time_s: float = 0.5
    max_lookahead_m: float = 0.0001
    recovery_position_start_m: float = 0.000025
    recovery_position_stop_m: float = 0.0001
    recovery_orientation_start_rad: float = 0.0025
    recovery_orientation_stop_rad: float = 0.01

    def __post_init__(self):
        values = [getattr(self, item.name) for item in fields(self)]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Feedback parameters must be finite and positive")
        if (
            self.recovery_position_start_m >= self.recovery_position_stop_m
            or self.recovery_orientation_start_rad >= self.recovery_orientation_stop_rad
        ):
            raise ValueError("Feedback recovery start thresholds must precede stop thresholds")


def _pose(value, name):
    pose = np.asarray(value, dtype=float).copy()
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"{name} must be a finite position and nonzero xyzw quaternion")
    norm = np.linalg.norm(pose[3:])
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError(f"{name} must have a finite nonzero quaternion norm")
    pose[3:] /= norm
    return pose


def _rotation(quaternion):
    x, y, z, w = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _orientation_error(first, second):
    first = first / np.linalg.norm(first)
    second = second / np.linalg.norm(second)
    # Quaternion signs encode the same rotation; atan2 retains small-angle detail.
    if np.dot(first, second) < 0:
        second = -second
    return float(4 * np.arctan2(np.linalg.norm(first - second), np.linalg.norm(first + second)))


def _gate(error, start, stop):
    return float(np.clip((stop - error) / (stop - start), 0, 1))


class FeedbackReferenceController:
    """Stateless, bounded arc following with geometric recovery and lag gating.

    Only ``needle_pose`` and ``target_pose`` are read from each snapshot. Both
    are already represented in the privileged teacher's 43-dimensional state.
    Translation offsets at reset first drive the command back to the projected
    measured arc pose. Advancing resumes as pose error decreases. A stalled
    needle cannot make the command continue indefinitely along the arc.

    The planned angular range must be less than one revolution. Large rotations
    outside that range, severe axis misalignment, contact recovery and damaged
    tissue are outside this local geometric controller's validated assumptions.
    """

    def __init__(self, geometry, config, stage="exit", *, parameters=None):
        from isaaclab_suturebot.control import require_free_needle

        require_free_needle(geometry, operation="Needle reference controller")
        require_free_needle(getattr(config, "control_mode", "free_needle"), operation="Needle reference controller")
        if stage not in {"approach", "insert", "exit", "extract"}:
            raise ValueError(f"Unsupported feedback reference stage: {stage}")
        if (
            not np.isfinite([config.frame_dt, config.translation_step, config.rotation_step]).all()
            or min(config.frame_dt, config.translation_step, config.rotation_step) <= 0
        ):
            raise ValueError("Feedback action timestep and step sizes must be finite and positive")
        self.parameters = FeedbackReferenceParameters() if parameters is None else parameters
        if not isinstance(self.parameters, FeedbackReferenceParameters):
            raise TypeError("parameters must be FeedbackReferenceParameters")
        self.config, self.stage = config, stage
        self.ready_pose = _pose(geometry["ready_pose"], "ready_pose")
        self.plan = {
            key: np.asarray(value, dtype=float).copy() if isinstance(value, (np.ndarray, list, tuple)) else value
            for key, value in geometry["insertion_plan"].items()
        }
        for key in ("center", "radial", "tangent", "axis", "arc_center_local"):
            value = np.asarray(self.plan[key])
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"Plan {key} must be a finite three-vector")
        local = np.asarray(self.plan["local_basis"])
        world = np.column_stack([self.plan[key] for key in ("radial", "tangent", "axis")])
        for basis in (local, world):
            if (
                basis.shape != (3, 3)
                or not np.isfinite(basis).all()
                or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(basis), 1, atol=1e-5)
            ):
                raise ValueError("Plan bases must be proper orthonormal rotations")
        self.initial_angle = float(self.plan["initial_angle"])
        self.finish_angle = float(self.plan["finish_angle"])
        if stage == "extract":
            self.finish_angle += float(geometry["needle_span"])
        self.radius = float(self.plan["radius"])
        if (
            not np.isfinite([self.initial_angle, self.finish_angle, self.radius]).all()
            or self.radius <= 0
            or not 0 < self.finish_angle - self.initial_angle < 2 * np.pi
        ):
            raise ValueError("Feedback requires a positive radius and a planned arc shorter than one revolution")

    def phase(self, pose):
        """Project orientation onto the plan and unwrap across +/-pi statelessly."""
        pose = _pose(pose, "pose")
        radial = _rotation(pose[3:]) @ self.plan["local_basis"][:, 0]
        projection = np.array([radial @ self.plan["radial"], radial @ self.plan["tangent"]])
        if np.linalg.norm(projection) < 1e-6:
            raise ValueError("Needle orientation has no usable radial projection onto the planned arc")
        wrapped = np.arctan2(projection[1], projection[0])
        middle = (self.initial_angle + self.finish_angle) / 2
        representative = wrapped + 2 * np.pi * np.round((middle - wrapped) / (2 * np.pi))
        # Source quaternions are float32. The inverse smoothstep has an infinite
        # slope at zero distance, so roundoff at the ready pose must not appear
        # as real initial progress. This is much smaller than the first command.
        for endpoint in (self.initial_angle, self.finish_angle):
            if abs(representative - endpoint) < 2e-7:
                return endpoint
        return float(np.clip(representative, self.initial_angle, self.finish_angle))

    def nominal_advance(self, phase):
        """Arc increment from spatial progress using the proven nominal ramp.

        Inverting integrated smoothstep gives a trajectory parameter from the
        current phase. It is recomputed on every call; a held observation always
        gives the same increment. At canonical reset the first increment is
        nonzero, avoiding a zero-speed fixed point.
        """
        if not np.isfinite(phase):
            raise ValueError("Arc phase must be finite")
        params = self.parameters
        distance = max(0.0, (float(phase) - self.initial_angle) * self.radius)
        ramp_length = 0.5 * params.speed_m_s * params.ramp_time_s
        if distance >= ramp_length:
            return params.speed_m_s * self.config.frame_dt / self.radius
        lower, upper = 0.0, 1.0
        for _ in range(36):
            fraction = (lower + upper) / 2
            reached = params.speed_m_s * params.ramp_time_s * (fraction**3 - 0.5 * fraction**4)
            if reached < distance:
                lower = fraction
            else:
                upper = fraction
        parameter = (lower + upper) / 2 * params.ramp_time_s + self.config.frame_dt
        fraction = min(parameter / params.ramp_time_s, 1.0)
        following = params.speed_m_s * (
            params.ramp_time_s * (fraction**3 - 0.5 * fraction**4) + max(0.0, parameter - params.ramp_time_s)
        )
        return max(0.0, following - distance) / self.radius

    def decision(self, snapshot):
        """Return the desired servo setpoint and local errors for physical audits.

        This method computes commands only. It never changes a snapshot or the
        physical needle. Success still requires the ordinary task event checks.
        """
        measured = _pose(snapshot["needle_pose"], "needle_pose")
        commanded = _pose(snapshot["target_pose"], "target_pose")
        if self.stage == "approach":
            return {"target_pose": self.ready_pose.copy(), "stage": self.stage}
        phase, command_phase = self.phase(measured), self.phase(commanded)
        projected, command_projected = pose_at(self.plan, phase), pose_at(self.plan, command_phase)
        position_error = max(
            np.linalg.norm(measured[:3] - projected[:3]), np.linalg.norm(commanded[:3] - command_projected[:3])
        )
        orientation_error = max(
            _orientation_error(measured[3:], projected[3:]),
            _orientation_error(commanded[3:], command_projected[3:]),
        )
        position_lag = float(np.linalg.norm(commanded[:3] - measured[:3]))
        orientation_lag = _orientation_error(commanded[3:], measured[3:])
        params = self.parameters

        def attenuation(position, orientation):
            return min(
                _gate(position, params.recovery_position_start_m, params.recovery_position_stop_m),
                _gate(orientation, params.recovery_orientation_start_rad, params.recovery_orientation_stop_rad),
            )

        recovery, lag = attenuation(position_error, orientation_error), attenuation(position_lag, orientation_lag)
        base = max(phase, command_phase)
        advance = self.nominal_advance(base) * recovery * lag
        if recovery == 0:
            # Recover the measured phase's circle instead of advancing a displaced arc.
            desired = phase
        elif command_phase - phase >= params.max_lookahead_m / self.radius:
            # Keep an existing on-arc setpoint while a stalled servo catches up.
            desired = command_phase
        else:
            desired = min(base + advance, phase + params.max_lookahead_m / self.radius, self.finish_angle)
        return {
            "target_pose": pose_at(self.plan, desired),
            "stage": self.stage,
            "measured_phase_rad": phase,
            "command_phase_rad": command_phase,
            "desired_phase_rad": desired,
            "position_error_m": float(position_error),
            "orientation_error_rad": orientation_error,
            "servo_position_lag_m": position_lag,
            "servo_orientation_lag_rad": orientation_lag,
            "recovery_gate": recovery,
            "servo_lag_gate": lag,
        }

    def __call__(self, snapshots):
        actions = [
            action_to(_pose(item["target_pose"], "target_pose"), self.decision(item)["target_pose"], self.config)
            for item in snapshots
        ]
        result = np.asarray(actions, dtype=np.float32).reshape(-1, 6)
        if not np.isfinite(result).all() or np.any(np.abs(result) > 1):
            raise ValueError("Feedback reference could not produce finite bounded servo commands")
        return result
