"""Finite-servo reference controls for physical reachability validation.

These controls are geometric reference commands, not trained policies and not
recorded trajectories. The MuJoCo/FEM solver determines the resulting motion.
"""

from __future__ import annotations

import numpy as np
import warp as wp


def pose_at(plan, angle):
    radial = np.cos(angle) * plan["radial"] + np.sin(angle) * plan["tangent"]
    tangent = -np.sin(angle) * plan["radial"] + np.cos(angle) * plan["tangent"]
    rotation = np.column_stack((radial, tangent, plan["axis"])) @ plan["local_basis"].T
    quaternion = np.asarray(wp.quat_from_matrix(wp.mat33(*rotation.astype(np.float32).reshape(-1))), dtype=float)
    return np.r_[plan["center"] - rotation @ plan["arc_center_local"], quaternion]


def action_to(old, target, config, *, strict=False):
    rotation = np.asarray(wp.quat(*target[3:]) * wp.quat_inverse(wp.quat(*old[3:])), dtype=float)
    if rotation[3] < 0:
        rotation = -rotation
    sine = np.linalg.norm(rotation[:3])
    rotvec = rotation[:3] * 2 * np.arctan2(sine, rotation[3]) / max(sine, 1e-12)
    raw = np.r_[(target[:3] - old[:3]) / config.translation_step, rotvec / config.rotation_step]
    if strict and np.max(np.abs(raw)) > 1 + 1e-5:
        raise ValueError("Reference command exceeds the configured action-rate limits")
    return np.clip(raw, -1, 1)


class ReferenceController:
    def __init__(self, geometry, config, stage="exit"):
        from isaaclab_suturebot.control import require_free_needle

        require_free_needle(geometry, operation="Needle reference controller")
        require_free_needle(getattr(config, "control_mode", "free_needle"), operation="Needle reference controller")
        self.geometry, self.config, self.stage = geometry, config, stage

    def __call__(self, snapshots):
        from newton_solver_suturebot.examples._needle_insertion_drive import ramp_distance

        plan = self.geometry["insertion_plan"]
        actions = []
        for item in snapshots:
            if self.stage == "approach":
                target = self.geometry["ready_pose"]
            else:
                time_s = item["diagnostics"]["physical_time_s"] + self.config.frame_dt
                finish = plan["finish_angle"]
                if self.stage == "extract":
                    finish += self.geometry["needle_span"]
                angle = min(plan["initial_angle"] + ramp_distance(time_s, 0.003) / plan["radius"], finish)
                target = pose_at(plan, angle)
            actions.append(action_to(item["target_pose"], target, self.config))
        return np.asarray(actions, dtype=np.float32)
