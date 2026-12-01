"""Demo of the needle-insertion task's scene, not training: the solver's scripted procedure drives one environment's
world through the scene's stitch, lets go, takes the needle again and pulls it through.

The procedure commands the world and Isaac Lab steps it frame by frame, outside the task's step. Without a visualizer
the demo path-traces each frame with OVRTX as the endoscope sees it: the frames stream to the browser where
``SUTUREBOT_STREAM_CLIENT`` names ovstream's client (the Docker image), every ``--save_every`` frames one is saved,
and the stage they are rendered from is written to ``--output``. With ``--visualizer newton_gl`` Isaac Lab's OpenGL
viewer draws the frames instead, and streams them to the same page.

    python scripts/render_demo.py [--frames 1500] [--save_every 150] [--visualizer newton_gl]
"""

import argparse
import os
import sys
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import isaaclab_suturebot.tasks  # noqa: F401

TASK = "SutureBot-Needle-Insertion-dVRK"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--frames", type=int, default=1500, help="Frames of the procedure to render.")
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--output", type=Path, default=Path("outputs/render"), help="Directory of the stage and frames.")
parser.add_argument("--save_every", type=int, default=0, help="Save a frame every this many frames; 0 saves none.")
add_launcher_args(parser)
# The demo path-traces its own frames unless a visualizer is asked for, which then draws them.
parser.set_defaults(visualizer="none")
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0], *hydra_args]

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = 1
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    from newton_solver_suturebot import GraspProcedure

    from isaaclab_suturebot.physics import NewtonSutureManager
    from isaaclab_suturebot.render import open_model_stage
    from isaaclab_suturebot.streaming import BrowserStream
    from isaaclab_suturebot.tasks.needle_insertion.mdp.events import VIEW_EYE, VIEW_TARGET

    sim = env.unwrapped.sim
    solver, config = NewtonSutureManager.solver, NewtonSutureManager.config
    procedure = GraspProcedure(solver, config)
    observed, place = solver.observe(), solver.origins[0]
    renderer = stream = None
    if not sim.has_active_visualizers():
        args.output.mkdir(parents=True, exist_ok=True)
        renderer = open_model_stage(
            args.output / "stage.usda",
            NewtonSutureManager.get_model(),
            NewtonSutureManager.get_state_0(),
            place + VIEW_EYE,
            place + VIEW_TARGET,
            50.0,
            args.width,
            args.height,
            thread_samples=len(observed["thread_positions"][0]),
            thread_radius=config.thread_radius_m,
        )
        client = os.environ.get("SUTUREBOT_STREAM_CLIENT")
        if client:
            stream = BrowserStream(client, args.width, args.height, torch.device(env.unwrapped.device))

    for frame in range(args.frames):
        report = procedure.command(observed)
        sim.step(render=False)
        observed = solver.observe()
        if renderer is None:
            sim.render()
        else:
            state = NewtonSutureManager.get_state_0()
            image = renderer.render(state.body_q, state.particle_q, observed["thread_positions"][0])
            if stream is not None:
                stream.publish(image)
            if args.save_every and frame % args.save_every == 0:
                from PIL import Image

                Image.fromarray(image.cpu().numpy()).save(args.output / f"{frame:05d}.png")
        if observed["status"][0] != "running" or report[0]["phase"] == "stopped":
            print(f"[INFO]: The procedure ended at frame {frame}: {observed['status'][0]}.")
            break
    if renderer is not None:
        renderer.close()
    env.close()
