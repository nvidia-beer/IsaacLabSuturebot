"""Demo of the needle-insertion task's scene, not training: the solver's scripted procedure drives one environment's
world through the scene's stitch, lets go, takes the needle again and pulls it through, path-traced by OVRTX as the
endoscope sees it.

The procedure commands the world and Isaac Lab steps it frame by frame, outside the task's step. The frames stream to
the browser where ``SUTUREBOT_STREAM_CLIENT`` names ovstream's client (the Docker image), and every ``--save_every``
frames one is saved. The stage the frames are rendered from is written to ``--output``.

    python scripts/render_demo.py [--frames 1500] [--save_every 150]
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
# The demo's frames are its own; a visualizer would render the scene a second time.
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

    solver, config = NewtonSutureManager.solver, NewtonSutureManager.config
    procedure = GraspProcedure(solver, config)
    observed, place = solver.observe(), solver.origins[0]
    args.output.mkdir(parents=True, exist_ok=True)
    model, state = NewtonSutureManager.get_model(), NewtonSutureManager.get_state_0()
    renderer = open_model_stage(
        args.output / "stage.usda",
        model,
        state,
        place + VIEW_EYE,
        place + VIEW_TARGET,
        50.0,
        args.width,
        args.height,
        thread_samples=len(observed["thread_positions"][0]),
        thread_radius=config.thread_radius_m,
    )
    client = os.environ.get("SUTUREBOT_STREAM_CLIENT")
    device = torch.device(env.unwrapped.device)
    stream = BrowserStream(client, args.width, args.height, device) if client else None

    for frame in range(args.frames):
        report = procedure.command(observed)
        env.unwrapped.sim.step(render=False)
        observed = solver.observe()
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
    renderer.close()
    env.close()
