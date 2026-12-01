"""Termination terms: the stitch done, the needle dropped, and a suture world that stopped."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, TerminationTermCfg

from .progress import stitch_progress
from .targets import stitch_targets
from .task import DROP_SECONDS, needle_held, needle_in_tissue, suture_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class stitch_done(ManagerTermBase):
    """Update the stitch's measures every step (:class:`.progress.StitchProgress`) and terminate once the tip has passed
    both walls of the wound: the episode ends at the exit."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.progress = stitch_progress(env)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.progress.reset(env_ids)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        self.progress.update(suture_state(env), stitch_targets(env).positions())
        return self.progress.success.clone()


class needle_dropped(ManagerTermBase):
    """Terminate once neither the jaws nor the tissue have held the needle for ``seconds``.

    The count starts once the needle was held in the episode, so the jaws may first close on it.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.loose_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.was_held = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.loose_steps[ids] = 0
        self.was_held[ids] = False

    def __call__(self, env: ManagerBasedRLEnv, seconds: float = DROP_SECONDS) -> torch.Tensor:
        state = suture_state(env)
        held = needle_held(state) | needle_in_tissue(state)
        self.was_held |= held
        self.loose_steps = torch.where(held | ~self.was_held, 0, self.loose_steps + 1)
        return self.loose_steps >= math.ceil(seconds / env.step_dt)


def suture_stopped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The suture world stopped: its solver gave up, or the needle reached tissue that is not simulated."""
    return ~suture_state(env)["running"]
