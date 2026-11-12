"""Compare geometric controls on one real physical episode per world.

This guarded file can be launched by multiprocessing spawn. It does not train a
policy, reset completed worlds, render images or alter the simulated needle pose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from isaaclab_suturebot.terminal_evidence import extraction_success_requirements, terminal_evidence


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=("feedback", "clock"), default="feedback")
    parser.add_argument("--stage", choices=("approach", "insert", "exit", "extract"), default="exit")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--reset-position-noise", type=float, default=0.0003, metavar="METRES")
    parser.add_argument("--episode-seconds", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.num_envs < 8:
        parser.error("Reference validation requires at least eight simultaneous scenes.")
    if not np.isfinite(args.episode_seconds) or args.episode_seconds <= 0:
        parser.error("episode-seconds must be finite and positive.")
    if not np.isfinite(args.reset_position_noise) or args.reset_position_noise < 0:
        parser.error("reset-position-noise must be finite and nonnegative.")
    if args.seed < 0:
        parser.error("seed must be nonnegative.")
    if args.output is None:
        args.output = Path(f"outputs/{args.reference}_{args.stage}_check.json")
    return args


def collect_first_episodes(pool, controller, task, *, num_envs, max_steps):
    """Freeze each world's first outcome before later physical settling occurs."""
    outcomes = [None] * num_envs
    first_decisions, last_decisions = [None] * num_envs, [None] * num_envs
    observations = pool.observe()
    for step in range(max_steps):
        active = [index for index, item in enumerate(outcomes) if item is None]
        actions = np.zeros((num_envs, 6), dtype=np.float32)
        commands = np.asarray(controller([observations[index] for index in active]), dtype=np.float32)
        if commands.shape != (len(active), 6) or not np.isfinite(commands).all() or np.any(np.abs(commands) > 1):
            raise ValueError("Reference must produce finite bounded actions for the active worlds")
        actions[active] = commands
        if hasattr(controller, "decision"):
            for index in active:
                decision = json_value(controller.decision(observations[index]))
                if first_decisions[index] is None:
                    first_decisions[index] = decision
                last_decisions[index] = decision
        observations = pool.step(actions)
        _, done, metrics = task.update(observations, actions)
        for index in active:
            timeout = step + 1 == max_steps and not bool(done[index])
            if bool(done[index]) or timeout:
                item = observations[index]
                diagnostics = item["diagnostics"]
                outcomes[index] = json_value(
                    {
                        "env_id": int(item["env_id"]),
                        "steps": step + 1,
                        "physical_time_s": diagnostics["physical_time_s"],
                        "success": bool(metrics["success"][index]),
                        "failure": bool(metrics["failure"][index]),
                        "timeout": timeout,
                        "valid_entry": bool(metrics["valid_entry"][index]),
                        "valid_exit": bool(metrics["valid_exit"][index]),
                        "first_entry_error_m": metrics["first_entry_error_m"][index],
                        "final_exit_error_m": metrics["final_exit_error_m"][index],
                        "failure_reason": diagnostics.get("failure_reason"),
                        "interaction_events": diagnostics.get("interaction_events", []),
                        "terminal_needle_pose": item["needle_pose"],
                        "terminal_target_pose": item["target_pose"],
                        "terminal_diagnostics": diagnostics,
                        "terminal_evidence": terminal_evidence(item, metrics, index),
                        "first_pre_action_feedback": first_decisions[index],
                        "last_pre_action_feedback": last_decisions[index],
                    }
                )
        if all(item is not None for item in outcomes):
            return outcomes, step + 1
    return outcomes, max_steps


def source_hashes(paths):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def main(argv=None):
    args = parse_args(argv)
    from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

    from isaaclab_suturebot import curriculum, feedback_reference, reference
    from isaaclab_suturebot.scaling import validate_gate

    config = SutureSceneConfig(device=args.device, seed=args.seed, reset_position_noise_m=args.reset_position_noise)
    gate = validate_gate(args.gate, num_envs=args.num_envs, config=config, device=args.device)
    gate_digest = hashlib.sha256(args.gate.read_bytes()).hexdigest()
    paths = {
        "scripts/check_feedback_reference.py": Path(__file__),
        "isaaclab_suturebot/curriculum.py": Path(curriculum.__file__),
        "isaaclab_suturebot/clearance.py": Path(curriculum.__file__).with_name("clearance.py"),
        "isaaclab_suturebot/reference.py": Path(reference.__file__),
        "isaaclab_suturebot/terminal_evidence.py": Path(reference.__file__).with_name("terminal_evidence.py"),
    }
    if args.reference == "feedback":
        paths["isaaclab_suturebot/feedback_reference.py"] = Path(feedback_reference.__file__)
    before = source_hashes(paths)
    controller_type = {
        "feedback": feedback_reference.FeedbackReferenceController,
        "clock": reference.ReferenceController,
    }[args.reference]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    max_steps = int(np.ceil(args.episode_seconds / config.frame_dt))
    with ParallelSutureScenes(config, num_envs=args.num_envs, log_dir=args.output.with_suffix(".workers")) as pool:
        geometry = pool.geometry()
        task = curriculum.TaskProgress(args.num_envs, stage=args.stage, geometry=geometry)
        controller = controller_type(geometry, config, stage=args.stage)
        outcomes, steps = collect_first_episodes(pool, controller, task, num_envs=args.num_envs, max_steps=max_steps)
    validate_gate(args.gate, num_envs=args.num_envs, config=config, device=args.device)
    if source_hashes(paths) != before or hashlib.sha256(args.gate.read_bytes()).hexdigest() != gate_digest:
        raise RuntimeError("Task/controller sources or scaling evidence changed during validation")
    successes = sum(item["success"] for item in outcomes)
    failures = sum(item["failure"] for item in outcomes)
    timeouts = sum(item["timeout"] for item in outcomes)
    report = json_value(
        {
            "schema_version": 1,
            "created_utc": datetime.now(UTC).isoformat(),
            "reference": args.reference,
            "controller": f"{controller_type.__module__}:{controller_type.__name__}",
            "controller_configuration": asdict(controller.parameters)
            if args.reference == "feedback"
            else {"nominal_speed_m_s": 0.003, "ramp_time_s": 0.5},
            "stage": args.stage,
            "num_envs": args.num_envs,
            "seed": args.seed,
            "episode_seconds": args.episode_seconds,
            "max_episode_steps": max_steps,
            "scene_steps_executed": steps,
            "episodes_completed": len(outcomes),
            "successes": successes,
            "failures": failures,
            "timeouts": timeouts,
            "success_rate": successes / args.num_envs,
            "episodes": outcomes,
            "wall_seconds": time.perf_counter() - started,
            "physical_scene_configuration": asdict(config),
            "entry_position_m": geometry["entry_position"],
            "exit_position_m": geometry["exit_position"],
            "insertion_plan": geometry["insertion_plan"],
            "task_tolerance_m": task.tolerance,
            "extraction_success_requirements": extraction_success_requirements(task.tolerance),
            "terminal_evidence_timing": "post-action at the first outcome, before subsequent physics steps; null means unavailable or nonfinite",
            "source_sha256": before,
            "scaling_evidence": str(args.gate.resolve()),
            "scaling_evidence_sha256": gate_digest,
            "scaling_gate": gate,
            "solver_fingerprint": gate["solver_fingerprint"],
            "runtime_identity": gate["runtime_identity"],
            "zero_actions_after_first_outcome": True,
            "automatic_resets": False,
            "learned_policy": False,
            "camera": None,
            "scope": "geometric physical reference; held needle only; no learned policy, robot, thread or knot",
        }
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {
        "reference": args.reference,
        "stage": args.stage,
        "successes": successes,
        "failures": failures,
        "timeouts": timeouts,
        "episodes": len(outcomes),
        "wall_seconds": report["wall_seconds"],
        "output": str(args.output.resolve()),
    }
    for key in ("first_entry_error_m", "final_exit_error_m"):
        values = [item[key] for item in outcomes if item[key] is not None]
        summary[key] = {"accepted_count": len(values), "max": max(values)} if values else {"accepted_count": 0}
    print(json.dumps(summary, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
