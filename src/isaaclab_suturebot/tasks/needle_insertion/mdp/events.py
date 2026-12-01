"""Event terms: the suture worlds before the simulation starts, and each episode's start with a new stitch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from .targets import stitch_targets
from .task import env_indices, suture_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# The solver example's inspection view of a world, from that world's origin [m]: the tissue and the thread framed along
# (0, -1, 0.65) at the visualizers' focal length of 12 mm.
VIEW_EYE = (0.0298, -0.1092, 0.0375)
VIEW_TARGET = (0.0298, -0.0463, -0.0033)


def add_suture_worlds(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Give the Newton manager the scene of ``fem_needle_grasp``: one world of it at each environment's origin.

    The visualizers look at the first world: the scene is a few centimetres across. They draw each world's thread from
    the step's observation, which the terms read too, and its target entry and exit, blue and green as the paper's
    point labels. In the Docker image their frames stream to the browser.
    """
    from newton_solver_suturebot import SutureSceneConfig

    from isaaclab_suturebot.display import draw_stitch, draw_thread, stitch_markers, thread_markers
    from isaaclab_suturebot.physics import NewtonSutureManager
    from isaaclab_suturebot.physics_cfg import FRAME_DT
    from isaaclab_suturebot.streaming import stream_visualizer

    config = SutureSceneConfig.needle_grasp(device=str(env.device), frame_dt=FRAME_DT)
    origins = env.scene.env_origins.cpu().numpy()
    NewtonSutureManager.add_worlds(config, origins)
    env.sim.set_camera_view(tuple(origins[0] + VIEW_EYE), tuple(origins[0] + VIEW_TARGET))
    thread = thread_markers(config.thread_radius_m)
    env.sim.vis_marker_registry.add_callback(
        "thread",
        lambda _: draw_thread(thread, suture_state(env)["thread_positions"] + env.scene.env_origins[:, None]),
    )
    stitch = stitch_markers()
    env.sim.vis_marker_registry.add_callback(
        "stitch", lambda _: draw_stitch(stitch, stitch_targets(env).positions() + env.scene.env_origins[:, None])
    )
    stream_visualizer(env.sim)


def start_stitch(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Put each environment's world back to its start, the needle in the jaws, and draw its next stitch.

    The worlds are marked in Isaac Lab's reset mask on the device; ``forward`` has the solver put them back at once,
    so that the observation after the reset is of the start.
    """
    from isaaclab_suturebot.physics import NewtonSutureManager

    ids = env_indices(env, env_ids)
    NewtonSutureManager.invalidate_body_state(env_ids=wp.from_torch(ids.int()))
    NewtonSutureManager.forward()
    stitch_targets(env).draw(ids)
