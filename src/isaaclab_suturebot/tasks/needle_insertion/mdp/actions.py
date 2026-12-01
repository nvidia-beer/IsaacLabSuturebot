"""The tool action in the form of SutureBot's policies: the needle driver's next pose relative to its commanded pose.

SutureBot's low-level policy (its ``action_mode: "hybrid"``, after SRT) outputs Cartesian poses relative to each
tool's setpoint: the change of position in a fixed frame, the change of orientation in the tool's own frame and the
jaw angle as it is. The dVRK takes each pose with ``servo_cp`` and solves its inverse kinematics. Here the fixed
frame is the environment's, the setpoint is the palm's commanded pose (``SolverSuture.pose_target``) and the solver's
inverse kinematics takes each pose (``SolverSuture.take_tool_targets``); a pose beyond the tool's reach is not taken.
The forceps is parked in the solver: the action is the needle driver's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.envs.utils.io_descriptors import GenericActionIODescriptor
from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_angle_axis, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ACTION_DIM = 7
JAW_CLOSED = 0.5
"""Jaw value up to which the jaws stay closed: a policy that starts about 0 explores with the needle held."""


def frame_targets(start: torch.Tensor, moves: torch.Tensor, frames: int) -> torch.Tensor:
    """The palm targets (frames, worlds, 7) of the frames of one step, from the commanded poses ``start`` (worlds, 7).

    ``moves`` (worlds, 6) is the step's change of pose: of position in the fixed frame [m] and of orientation as a
    rotation vector in the palm's frame [rad]. The frames go equal parts of the way.
    """
    fractions = torch.arange(1, frames + 1, dtype=start.dtype)[:, None, None] / frames
    shifts, turns = fractions * moves[:, :3], fractions * moves[:, 3:6]
    turns = quat_from_angle_axis(turns.norm(dim=-1), turns)
    return torch.cat((start[:, :3] + shifts, quat_mul(start[:, 3:].expand_as(turns), turns)), dim=-1)


class ToolAction(ActionTerm):
    """Seven values per environment, clipped to [-1, 1]: the change of the palm's position and orientation and the
    jaw opening.

    ``[dx, dy, dz]`` move the palm's commanded position by up to the scene's translation step a frame, in the
    environment's axes; ``[rx, ry, rz]`` turn its commanded orientation by up to the scene's rotation step a frame,
    about the palm's axes. The frames of a step share the change equally. The seventh value commands the jaw opening:
    up to :data:`JAW_CLOSED` closes the jaws, above it they open in proportion, fully at 1; the jaw target follows by
    up to the scene's jaw step a frame. The tools are the suture solver's, not assets of the Isaac Lab scene.
    """

    cfg: ToolActionCfg

    def __init__(self, cfg: ToolActionCfg, env: ManagerBasedRLEnv):
        from isaaclab_suturebot.physics import NewtonSutureManager

        # ActionTerm's constructor looks up the scene asset of the term, which this term has none of.
        ManagerTermBase.__init__(self, cfg, env)
        self._IO_descriptor = GenericActionIODescriptor()
        self._export_IO_descriptor = False
        self._debug_vis_handle = None
        self._raw_actions = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        config = NewtonSutureManager.config
        self._frames = env.cfg.decimation
        steps = [config.translation_step] * 3 + [config.rotation_step] * 3
        self._largest_move = self._frames * torch.tensor(steps, dtype=torch.float64)
        self._jaw_step = config.jaw_step_rad
        self._opening = NewtonSutureManager.world.graspers[0].config.maximum_opening_rad
        self._targets = self._jaw_goal = None
        self._frame = 0

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        from isaaclab_suturebot.physics import NewtonSutureManager

        self._raw_actions[:] = actions
        self._processed_actions[:] = actions.clamp(-1.0, 1.0)
        # The commands are host arrays of the solver: one copy of the actions a step.
        processed = self._processed_actions.double().cpu()
        start = torch.from_numpy(NewtonSutureManager.solver.pose_target.copy())
        self._targets = frame_targets(start, processed[:, :6] * self._largest_move, self._frames).numpy()
        self._jaw_goal = ((processed[:, 6] - JAW_CLOSED) / (1.0 - JAW_CLOSED)).clamp(0.0, 1.0).numpy() * self._opening
        self._frame = 0

    def apply_actions(self):
        from isaaclab_suturebot.physics import NewtonSutureManager

        solver = NewtonSutureManager.solver
        solver.take_tool_targets(self._targets[self._frame])
        self._frame = min(self._frame + 1, self._frames - 1)
        jaw = solver.jaw_target
        jaw[:] = jaw + np.clip(self._jaw_goal - jaw, -self._jaw_step, self._jaw_step)


@configclass
class ToolActionCfg(ActionTermCfg):
    """Configuration of :class:`ToolAction`; ``asset_name`` is unused."""

    class_type: type = ToolAction
    asset_name: str = "tools"
