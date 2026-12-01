"""Observation terms of the needle insertion, read from the suture solver (:func:`.task.suture_state`).

Positions and velocities are in metres and seconds, relative to the place of the environment's world. A pose is its
position and its orientation as the first two rows of its rotation matrix, as SutureBot's GR00T data holds them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import matrix_from_quat

from .progress import PASSAGES, stitch_progress
from .targets import stitch_targets
from .task import suture_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def pose_features(pose: torch.Tensor) -> torch.Tensor:
    """Position (3) and the first two rows of the rotation matrix (6) of poses (..., 7; xyz, xyzw)."""
    return torch.cat((pose[..., :3], matrix_from_quat(pose[..., 3:7])[..., :2, :].flatten(-2)), dim=-1)


def tool_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Palm pose (9) and velocity (6), its commanded pose (9), the pose the action is relative to, jaw angles (2)
    and jaw targets (2) [rad]."""
    state = suture_state(env)
    pose, commanded = pose_features(state["gripper_pose"]), pose_features(state["gripper_target_pose"])
    jaws = (state["jaw_position_rad"], state["jaw_target_rad"])
    return torch.cat((pose, state["gripper_velocity"], commanded, *jaws), dim=-1)


def needle_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Needle pose (9), velocity (6), tip position (3) and pose in the palm's frame (9)."""
    state = suture_state(env)
    pose, in_palm = pose_features(state["needle_pose"]), pose_features(state["needle_relative_pose"])
    return torch.cat((pose, state["needle_velocity"], state["tip_position"], in_palm), dim=-1)


def stitch_goals(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The target entry and exit as the tissue moves (6), and each from the tip (6)."""
    targets = stitch_targets(env).positions()
    return torch.cat((targets.flatten(1), (targets - suture_state(env)["tip_position"][:, None]).flatten(1)), dim=-1)


def stitch_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Entered, tip in tissue, passages as a fraction of a stitch's, and the engaged track length [m]."""
    state = suture_state(env)
    return torch.stack(
        (
            stitch_progress(env).entered.float(),
            state["tip_in_tissue"].float(),
            state["passages"] / PASSAGES,
            state["engaged_track_length_m"],
        ),
        dim=-1,
    )


def jaw_forces(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normal force of each jaw on the needle [N]; for the critic."""
    return suture_state(env)["jaw_contact_normal_force_n"]


def target_limited(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Whether the last palm target was beyond the tool's reach and not taken; for the critic."""
    return suture_state(env)["gripper_target_limited"].float()[:, None]
