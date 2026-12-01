"""Curriculum term: the spread of the stitch targets grows with success, and the paper's measures are logged."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .progress import stitch_progress
from .targets import stitch_targets
from .task import env_indices

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class stitch_spread(ManagerTermBase):
    """Widen the spread of the stitch targets (:class:`.targets.StitchTargets`) by ``step`` whenever ``rate`` of the
    last ``window`` episodes since the spread last changed succeeded; the spread begins at ``start`` and ends at 1.

    Logs the spread and, over the last ``window`` episodes, the success rate and the mean insertion and exit errors
    [mm] of the episodes that measured them.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Success, insertion error and exit error [m] of the last episodes, oldest overwritten first.
        self.outcomes = torch.full((cfg.params["window"], 3), float("nan"), device=self.device)
        self.ended = self.since_change = 0
        stitch_targets(env).spread = cfg.params["start"]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | slice | None,
        window: int,
        rate: float,
        step: float,
        start: float,
    ) -> dict[str, float]:
        targets, progress = stitch_targets(env), stitch_progress(env)
        ids = env_indices(env, env_ids)
        # The first reset ends no episode.
        ids = ids[env.episode_length_buf[ids] > 0]
        rows = (self.ended + torch.arange(len(ids), device=self.device)) % window
        outcome = (progress.success[ids].float(), progress.insertion_error_m[ids], progress.exit_error_m[ids])
        self.outcomes[rows] = torch.stack(outcome, dim=-1)
        self.ended += len(ids)
        self.since_change += len(ids)
        last = self.outcomes[: min(self.ended, window)]
        success_rate = float(last[:, 0].mean()) if len(last) else 0.0
        if self.since_change >= window and success_rate >= rate and targets.spread < 1.0:
            targets.spread = min(1.0, targets.spread + step)
            self.since_change = 0
        logged = {"spread": targets.spread, "success_rate": success_rate}
        # RSL-RL averages a logged value over an iteration's resets and skips a missing one, not a NaN.
        for name, errors in (("insertion_error_mm", last[:, 1]), ("exit_error_mm", last[:, 2])):
            if not errors.isnan().all():
                logged[name] = 1000.0 * float(errors.nanmean())
        return logged
