"""The paper's measures of each episode's stitch, with partial-reset semantics."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .task import needle_held

PASSAGES = 2
"""Passages of the needle's tip through tissue that cross both walls of the wound, the paper's back and front wall:
in at the entry and out into the wound, in at the far wall and out at the exit."""


class StitchProgress:
    """Per episode, latched the first time each is observed:

    * ``entered``: the tip went into the tissue; ``insertion_error_m``, the distance of that first entry from the
      target entry [m], NaN before;
    * ``success``: the tip made :data:`PASSAGES` passages with the needle in the jaws, not a needle that fell through,
      in on the target entry's side of the wound and out on the target exit's, not in two bites of one side (the
      targets lie either side of the wound line); ``exit_error_m``, the distance of its last exit then from the target
      exit [m], NaN before.

    The targets move with the tissue: each distance is taken at the end of the step in which the event happened.
    ``entered_now`` and ``success_now`` are true on that step only.
    """

    def __init__(self, num_envs: int, device: str | torch.device):
        self.entered = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.success = torch.zeros_like(self.entered)
        self.entered_now = torch.zeros_like(self.entered)
        self.success_now = torch.zeros_like(self.entered)
        self.insertion_error_m = torch.full((num_envs,), float("nan"), device=device)
        self.exit_error_m = torch.full_like(self.insertion_error_m, float("nan"))

    def reset(self, env_ids: Sequence[int] | slice | torch.Tensor | None = None) -> None:
        """Reset only the requested environments."""
        ids = slice(None) if env_ids is None else env_ids
        for flags in (self.entered, self.success, self.entered_now, self.success_now):
            flags[ids] = False
        self.insertion_error_m[ids] = float("nan")
        self.exit_error_m[ids] = float("nan")

    def update(self, state: dict[str, torch.Tensor], targets: torch.Tensor) -> None:
        """Latch the measures from this step's suture state and target positions (envs, 2, 3) [m]."""
        # Distances of the first entry and the last exit from the target entry and exit (envs, 2, 2).
        distances = torch.linalg.vector_norm(
            torch.stack((state["entry_position"], state["exit_position"]), dim=1)[:, :, None] - targets[:, None], dim=-1
        )
        self.entered_now = ~self.entered & ~state["entry_position"][:, 0].isnan()
        self.insertion_error_m = torch.where(self.entered_now, distances[:, 0, 0], self.insertion_error_m)
        self.entered |= self.entered_now
        crossed = (distances[:, 0, 0] < distances[:, 0, 1]) & (distances[:, 1, 1] < distances[:, 1, 0])
        self.success_now = ~self.success & (state["passages"] >= PASSAGES) & needle_held(state) & crossed
        self.exit_error_m = torch.where(self.success_now, distances[:, 1, 1], self.exit_error_m)
        self.success |= self.success_now


def stitch_progress(env) -> StitchProgress:
    """The episode measures shared by the success termination, the rewards, the observations and the curriculum."""
    if not hasattr(env, "_stitch_progress"):
        env._stitch_progress = StitchProgress(env.num_envs, env.device)
    return env._stitch_progress
