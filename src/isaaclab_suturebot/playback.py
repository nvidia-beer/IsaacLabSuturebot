"""Small display-only helpers for bounded, single-world policy inspection."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


class InspectionControls:
    """Local Newton-viewer controls: pause is allowed; manual resets are disabled."""

    def _render_training_controls(self, imgui):
        label = "Resume Simulation" if self._paused_training else "Pause Simulation"
        if imgui.button(label):
            self._paused_training = not self._paused_training
        imgui.text("Policy inspection only; reset and dragging disabled")

    def is_reset_requested(self):
        return False

    def consume_reset_request(self):
        self._reset_requested = False
        return False


def fit_inspection_camera(points, *, width=1280, height=720, focal_length=12.0, view_direction=(0.65, -0.4, 1.0)):
    """Frame the bounds, with ``view_direction`` pointing from target to eye."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("Camera framing needs nonempty finite [N,3] points")
    if min(width, height, focal_length) <= 0 or not np.isfinite([width, height, focal_length]).all():
        raise ValueError("Camera dimensions and focal length must be finite and positive")
    target = (points.min(0) + points.max(0)) / 2
    radius = float(np.linalg.norm(points - target, axis=1).max())
    # Matches Isaac Lab's VisualizerCfg focal-length conversion, in millimeters.
    vertical = math.atan(15.2908 / (2 * focal_length))
    horizontal = math.atan(math.tan(vertical) * width / height)
    distance = max(0.075, 1.15 * radius / math.sin(min(vertical, horizontal)), radius + 0.02)
    direction = np.asarray(view_direction, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("Camera view direction must contain three finite values and be nonzero")
    direction = direction / np.linalg.norm(direction)
    return tuple(target + distance * direction), tuple(target)


def inspection_points(geometry, snapshot, stage):
    """Include accepted geometry and the planned needle sweep in initial framing."""
    centerline = np.asarray(geometry["needle_centerline"], dtype=float)
    pose = np.asarray(snapshot["needle_pose"], dtype=float)
    quaternion = pose[3:] / np.linalg.norm(pose[3:])
    temporary = 2 * np.cross(quaternion[:3], centerline)
    needle = centerline + quaternion[3] * temporary + np.cross(quaternion[:3], temporary) + pose[:3]
    points = [np.asarray(snapshot["tissue_positions"]), needle]
    plan = geometry.get("insertion_plan")
    if plan is not None:
        finish = plan["finish_angle"] + (geometry["needle_span"] if stage == "extract" else 0)
        for angle in np.linspace(plan["initial_angle"], finish, 33):
            radial = np.cos(angle) * plan["radial"] + np.sin(angle) * plan["tangent"]
            tangent = -np.sin(angle) * plan["radial"] + np.cos(angle) * plan["tangent"]
            rotation = np.column_stack((radial, tangent, plan["axis"])) @ np.asarray(plan["local_basis"]).T
            points.append((centerline - plan["arc_center_local"]) @ rotation.T + plan["center"])
    return np.concatenate(points)


def run_inspection(env, policy, observations, *, steps):
    """Advance at most one episode, respecting the viewer's close request."""
    import torch

    base = env.unwrapped
    if base.num_envs != 1 or type(steps) is not int or steps < 1:
        raise ValueError("Playback requires one world and a positive control-step bound")
    completed = 0
    reason = "step_bound"
    for _ in range(steps):
        if not base.sim.is_running():
            reason = "window_closed"
            break
        with torch.inference_mode():
            observations, _rewards, dones, _extras = env.step(policy(observations))
        completed += 1
        if bool(dones.any()):
            reason = "first_episode_finished"
            break
    return {"stop_reason": reason, "control_steps": completed}


def save_inspection_screenshot(visualizer, path):
    """Read the last displayed native viewport, never the student's camera buffer."""
    from PIL import Image

    if not visualizer.is_running():
        return False
    pixels = np.asarray(visualizer.render_rgb_array())
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError("Native viewport screenshot must be uint8 [H,W,3]")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output)
    return True
