"""Steps the needle-insertion task with random actions, as an untrained policy's, and times the measured steps.

Run alone, it measures the live speed. Under Nsight Systems (nsys/profile.sh), the profiler's capture holds only the
measured steps, after the warm-up steps have started the task and compiled its kernels.

    python nsys/profile_task.py [--num_envs 16] [--warmup 25] [--steps 20]
"""

import argparse
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import isaaclab_suturebot.tasks  # noqa: F401

TASK = "SutureBot-Needle-Insertion-dVRK"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--warmup", type=int, default=25, help="Environment steps before the measured ones.")
parser.add_argument("--steps", type=int, default=20, help="Measured environment steps.")
parser.add_argument("--std", type=float, default=0.2, help="Standard deviation of the actions, clipped to [-1, 1].")
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)
parser.set_defaults(visualizer="none")
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0], *hydra_args]

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    rng = np.random.default_rng(args.seed)

    def step():
        actions = np.clip(rng.normal(0.0, args.std, size=(args.num_envs, 7)), -1.0, 1.0)
        env.step(torch.tensor(actions, dtype=torch.float32, device=env.unwrapped.device))

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    started = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    torch.cuda.profiler.stop()
    frames = args.steps * env.unwrapped.cfg.decimation
    print(
        f"{args.num_envs} environments: {args.steps} steps, {frames} frames in {seconds:.2f} s,"
        f" {1000 * seconds / frames:.1f} ms a frame"
    )
    env.close()
