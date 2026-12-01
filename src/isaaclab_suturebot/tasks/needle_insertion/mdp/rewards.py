"""Reward terms: the tip's approach to its current target, the paper's insertion and exit errors, and success."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

from .progress import stitch_progress
from .targets import stitch_targets
from .task import suture_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class target_progress(ManagerTermBase):
    """Pay the decrease of the tip's distance to its current target, in units of ``scale`` [m]: the entry until the tip
    has entered, then the exit.

    A difference of distances has no incentive to hover. The step on which the target changes and the first step
    after a reset pay nothing.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.previous_distance = torch.zeros(self.num_envs, device=self.device)
        self.previous_target = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.previous_target[slice(None) if env_ids is None else env_ids] = -1

    def __call__(self, env: ManagerBasedRLEnv, scale: float = 0.001) -> torch.Tensor:
        target = stitch_progress(env).entered.long()
        position = stitch_targets(env).positions().gather(1, target[:, None, None].expand(-1, 1, 3))[:, 0]
        distance = torch.linalg.vector_norm(suture_state(env)["tip_position"] - position, dim=-1)
        progress = torch.where(target == self.previous_target, (self.previous_distance - distance) / scale, 0.0)
        self.previous_distance, self.previous_target = distance, target
        return progress


def accuracy(env: ManagerBasedRLEnv, scale: float = 0.002) -> torch.Tensor:
    """``exp(-error / scale)`` of the insertion error on the step the tip enters, and of the exit error on the step the
    stitch succeeds."""
    progress = stitch_progress(env)
    entry = torch.where(progress.entered_now, torch.exp(-progress.insertion_error_m / scale), 0.0)
    return entry + torch.where(progress.success_now, torch.exp(-progress.exit_error_m / scale), 0.0)


def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The tip passed both walls of the wound, on that step."""
    return stitch_progress(env).success_now.float()
