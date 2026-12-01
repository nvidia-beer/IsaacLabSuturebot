"""The many-world benchmark: the solver's scripted procedure in every environment, timed frame by frame.

Each frame the procedure (``GraspProcedure``) commands the tools of every world from the solver's observation and
Isaac Lab steps the physics. With ``--bare`` the same worlds stand at the same places in a plain Newton model and the
solver is stepped directly, without Isaac Lab's environment and step: run the two in turn, and the difference is what
Isaac Lab costs.

Printed by stage of the procedure (a frame's stage is that of most worlds): the frames, the time of the physics step
with the device synchronized, the time of the rest of the frame (the procedure and the observation), and the solver's
trials, accepted steps and halvings. Then each world's end: its stage, its status, its passages, whether the needle is
free, and its needle events in order. ``--output`` writes the frames and the worlds as JSON, each event with its time
and its position relative to the world's place.

    python nsys/profile_procedure.py [--num_envs 16] [--frames 720] [--bare] [--output FILE.json]
"""

import argparse
import json
import sys
import time
from collections import Counter

import gymnasium as gym
import numpy as np
import warp as wp

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import isaaclab_suturebot.tasks  # noqa: F401

TASK = "SutureBot-Needle-Insertion-dVRK"
COUNTS = ("trials", "accepted", "halvings")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--frames", type=int, default=720, help="Most frames to run; the procedure is done in about 1800.")
parser.add_argument("--bare", action="store_true", help="Step the solver directly, without Isaac Lab's environment.")
parser.add_argument("--output", help="JSON file for the frames and the worlds.")
add_launcher_args(parser)
parser.set_defaults(visualizer="none")
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0], *hydra_args]

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
args.device = env_cfg.sim.device


def run(solver, config, step):
    """Run the procedure in every world of ``solver``, ``step`` advancing them a frame; print and write the result."""
    from newton_solver_suturebot import GraspProcedure

    def counts():
        return np.array([solver.coupler.evaluations, solver.accepted_steps.sum(), solver.step_refinements.sum()])

    procedure = GraspProcedure(solver, config)
    observed, rows = solver.observe(), []
    for _ in range(args.frames):
        started = time.perf_counter()
        stages = [world["stage"] for world in procedure.command(observed)]
        # The run ends when the procedure of every world is done or its world has stopped.
        if all(
            stage == "done" or status != "running" for stage, status in zip(stages, observed["status"], strict=True)
        ):
            break
        before, stepped = counts(), time.perf_counter()
        step()
        wp.synchronize_device(solver.model.device)
        step_ms = 1000 * (time.perf_counter() - stepped)
        observed = solver.observe()
        rest_ms = 1000 * (time.perf_counter() - started) - step_ms
        row = {"stage": Counter(stages).most_common(1)[0][0], "step_ms": step_ms, "rest_ms": rest_ms}
        rows.append(row | dict(zip(COUNTS, (counts() - before).tolist(), strict=True)))

    print(f"{'stage':>9} {'frames':>6} {'step ms':>8} {'rest ms':>8} {'trials':>7} {'accepted':>8} {'halvings':>8}")
    for stage in (*dict.fromkeys(row["stage"] for row in rows), "all"):
        part = [row for row in rows if stage in ("all", row["stage"])]
        step_ms, rest_ms, trials, accepted = (
            np.mean([row[name] for row in part]) for name in ("step_ms", "rest_ms", "trials", "accepted")
        )
        halvings = sum(row["halvings"] for row in part)
        print(f"{stage:>9} {len(part):6d} {step_ms:8.1f} {rest_ms:8.2f} {trials:7.1f} {accepted:8.2f} {halvings:8d}")

    worlds = [
        {
            "place": origin.tolist(),
            "stage": stage,
            "status": status,
            "passages": progress["passages"],
            "needle_free": progress["needle_free"],
            "events": [
                {
                    "kind": event["kind"],
                    "time_s": event["time_s"],
                    "opening": event["opening"],
                    "reused": event["reused"],
                    "position": (np.array(event["position_m"]) - origin).tolist(),
                }
                for event in events
            ],
        }
        for origin, stage, status, progress, events in zip(
            solver.origins, stages, observed["status"], observed["task_progress"], solver.events, strict=True
        )
    ]
    print(f"{'world':>5} {'stage':>9} {'status':>8} {'passages':>8} {'free':>5}  events")
    for index, world in enumerate(worlds):
        kinds = " ".join(event["kind"] for event in world["events"])
        print(
            f"{index:5d} {world['stage']:>9} {world['status']:>8} {world['passages']:8d} {world['needle_free']!s:>5}"
            f"  {kinds}"
        )
    if args.output:
        with open(args.output, "w") as file:
            json.dump({"rows": rows, "worlds": worlds}, file)


if args.bare:
    import newton
    from newton_solver_suturebot import SolverSuture, SutureSceneConfig

    from isaaclab.cloner import grid_transforms

    from isaaclab_suturebot.physics import NewtonSutureManager

    # The task's worlds as its prestartup event and Isaac Lab's finalize make them, at Isaac Lab's environment origins.
    config = SutureSceneConfig.needle_grasp(device=args.device, frame_dt=env_cfg.sim.dt)
    NewtonSutureManager.add_worlds(config, grid_transforms(args.num_envs, env_cfg.scene.env_spacing)[0])
    builder = newton.ModelBuilder()
    NewtonSutureManager._prepare_builder_for_finalize(builder)
    solver = SolverSuture(builder.finalize(device=args.device), NewtonSutureManager.world, NewtonSutureManager.settings)
    run(solver, config, lambda: solver.step(solver.state, solver.state, None, None, env_cfg.sim.dt))
    solver.close()
else:
    with launch_simulation(env_cfg, args):
        env = gym.make(TASK, cfg=env_cfg)
        env.reset()
        from isaaclab_suturebot.physics import NewtonSutureManager

        sim = env.unwrapped.sim
        run(NewtonSutureManager.solver, NewtonSutureManager.config, lambda: sim.step(render=False))
        env.close()
