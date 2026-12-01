"""The stitch of each episode: its entry and exit points on the pad, bound to the tissue as the paper's point labels.

SutureBot conditions its policies on an insertion and an exit point marked on the endoscope image. Each episode here
draws its own: the stitch of the solver's scene, shifted along the wound and shortened, each by a random amount
within the spread of the curriculum. A point is a material point of the pad's surface, the weights of the nodes of
the triangle under it (``SutureWorld.material_point``), so it moves with the tissue. The solver's plan of the scene's
stitch only places the start, the needle in the jaws over that stitch's entry; it never constrains the needle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

MAX_SHIFT_M = 0.003
"""Largest shift of the stitch along the wound, either way [m]."""
MIN_BITE_M = 0.008
"""Shortest bite from entry to exit [m]; the scene's is 10 mm. Every stitch within these bounds crosses both walls of
the wound with the needle of the scene."""


def stitch_points(middle: np.ndarray, across: np.ndarray, shifts: np.ndarray, bites: np.ndarray) -> np.ndarray:
    """Entry and exit xy (stitches, 2, 2) [m] of stitches of length ``bites`` along ``across`` (unit, entry to exit),
    their middles moved from ``middle`` by ``shifts`` along the wound, at right angles to ``across``."""
    along = np.array((-across[1], across[0]))
    middles = middle + np.asarray(shifts)[:, None] * along
    half = 0.5 * np.asarray(bites)[:, None] * across
    return np.stack((middles - half, middles + half), axis=1)


class StitchTargets:
    """Per environment, the entry and exit of its stitch as material points of its world's tissue.

    ``spread`` (0 to 1, the curriculum's) scales the range of the draw: shifts up to ``spread`` of
    :data:`MAX_SHIFT_M` either way, bites down to ``spread`` of the way from the scene's to :data:`MIN_BITE_M`. At 0
    every stitch is the scene's.
    """

    def __init__(self, origins: torch.Tensor, seed: int = 0):
        """``origins`` (envs, 3) [m] are Isaac Lab's environment origins, where the worlds stand."""
        from isaaclab_suturebot.physics import NewtonSutureManager

        config, solver = NewtonSutureManager.config, NewtonSutureManager.solver
        self.world, self.origins = NewtonSutureManager.world, origins
        num_envs, device = len(origins), origins.device
        entry, exit_point = np.asarray(config.entry_xy), np.asarray(config.exit_xy)
        self.middle, self.bite = (entry + exit_point) / 2, float(np.linalg.norm(exit_point - entry))
        self.across = (exit_point - entry) / self.bite
        self.spread = 0.0
        self.rng = np.random.default_rng(seed)
        # Each world's tissue nodes are its first particles.
        self.first_particle = torch.as_tensor(solver.layout.particle_start[:num_envs], device=device)
        self.nodes = torch.zeros((num_envs, 2, 3), dtype=torch.long, device=device)
        self.weights = torch.zeros((num_envs, 2, 3), device=device)
        self.draw(torch.arange(num_envs, device=device))

    def draw(self, env_ids: torch.Tensor) -> None:
        """Draw a new stitch for each of ``env_ids`` within the spread."""
        count = len(env_ids)
        shifts = self.spread * MAX_SHIFT_M * self.rng.uniform(-1.0, 1.0, count)
        bites = self.bite - self.spread * (self.bite - MIN_BITE_M) * self.rng.uniform(0.0, 1.0, count)
        stitches = stitch_points(self.middle, self.across, shifts, bites)
        points = [self.world.material_point(*xy) for xy in stitches.reshape(-1, 2)]
        nodes, weights = (np.array([getattr(p, name) for p in points]) for name in ("node_indices", "weights"))
        self.nodes[env_ids] = self.nodes.new_tensor(nodes).view(count, 2, 3)
        self.weights[env_ids] = self.weights.new_tensor(weights).view(count, 2, 3)

    def positions(self) -> torch.Tensor:
        """Where each environment's entry and exit are now (envs, 2, 3), relative to its origin [m]."""
        from isaaclab_suturebot.physics import NewtonSutureManager

        particles = wp.to_torch(NewtonSutureManager.solver.state.particle_q)
        rows = self.first_particle[:, None, None] + self.nodes
        return (particles[rows] * self.weights[..., None]).sum(-2) - self.origins[:, None]


def stitch_targets(env: ManagerBasedRLEnv) -> StitchTargets:
    """The stitch targets of the environment, made on first use: after the solver is built."""
    if not hasattr(env, "_stitch_targets"):
        env._stitch_targets = StitchTargets(env.scene.env_origins)
    return env._stitch_targets
