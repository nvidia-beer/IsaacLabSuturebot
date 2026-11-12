"""Train the privileged PPO teacher or distill it into a stereo camera student."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path


def prepare_output_directory(path):
    """Keep periodic checkpoints' shared task metadata immutable across runs."""
    path = Path(path)
    if (path / "run.json").exists() or any(path.glob("*.pt")):
        raise ValueError(
            f"Training output already contains a run or checkpoints: {path}. "
            "Resume with --checkpoint and a new --output directory to preserve the original task metadata."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("teacher", "student"), default="teacher")
    result.add_argument("--stage", choices=("approach", "insert", "exit", "extract"), default="approach")
    result.add_argument("--num-envs", type=int, default=8)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--iterations", type=int, default=1000)
    result.add_argument("--steps-per-env", type=int, default=32)
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    result.add_argument("--output", type=Path)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--camera-source", choices=("auto", "recording"), default="auto")
    result.add_argument("--image-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    result.add_argument("--camera-distance-scale", type=float)
    result.add_argument(
        "--student-inputs",
        choices=("stereo", "stereo-command"),
        default="stereo",
        help="Student receives stereo RGB only by default; stereo-command also exposes the commanded tool pose",
    )
    result.add_argument("--episode-seconds", type=float, help="Default: 14 for extraction, 8 for other stages")
    return result


def main():
    args = parser().parse_args()
    if args.episode_seconds is None:
        args.episode_seconds = 14.0 if args.stage == "extract" else 8.0
    if args.mode == "student" and args.checkpoint is None:
        raise SystemExit("Stereo distillation requires --checkpoint from a trained state teacher")
    if min(args.num_envs, args.iterations, args.steps_per_env) < 1:
        raise SystemExit("Scene, iteration, and rollout counts must be positive")
    from isaaclab_suturebot.scaling import validate_gate

    report = validate_gate(args.gate, num_envs=args.num_envs)
    if args.device != report["device"]:
        raise SystemExit("Benchmark the requested physics device before training")
    checkpoint_info = None
    if args.checkpoint:
        from isaaclab_suturebot.checkpoints import validate_checkpoint

        checkpoint_info = validate_checkpoint(
            args.checkpoint,
            stage=args.stage,
            controller=args.mode,
            solver_fingerprint=report["solver_fingerprint"],
            allow_stage_transfer=args.mode == "teacher",
            runtime_identity=report["runtime_identity"],
            camera_source=args.camera_source,
            student_inputs=args.student_inputs if args.mode == "student" else None,
        )

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config, student_config
    from isaaclab_suturebot.tasks.env import SutureEnv
    from isaaclab_suturebot.tasks.env_cfg import SutureEnvCfg, SutureStereoEnvCfg

    cfg = SutureStereoEnvCfg() if args.mode == "student" else SutureEnvCfg()
    from isaaclab_suturebot.checkpoints import configure_camera, configure_teacher_observations

    configure_camera(cfg, checkpoint_info, image_size=args.image_size, distance_scale=args.camera_distance_scale)
    configure_teacher_observations(cfg, checkpoint_info)
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
    cfg.stage, cfg.camera_source, cfg.episode_length_s = args.stage, args.camera_source, args.episode_seconds
    cfg.scaling_report = str(args.gate.resolve())
    # Later stages start at a stable canonical pre-entry pose; approach learns
    # recovery from small free-air perturbations first.
    cfg.reset_position_noise_m = 0.0007 if args.stage == "approach" else 0.0
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    output = prepare_output_directory(args.output or Path("logs") / f"{stamp}_{args.mode}_{args.stage}")
    cfg.worker_log_dir = str(output / "workers")
    run_cfg = student_config(args.student_inputs) if args.mode == "student" else StatePPORunnerCfg()
    run_cfg.seed, run_cfg.device = args.seed, args.device
    run_cfg.num_steps_per_env, run_cfg.max_iterations = args.steps_per_env, args.iterations
    metadata = {
        "mode": args.mode,
        "stage": args.stage,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "iterations_requested": args.iterations,
        "steps_per_env": args.steps_per_env,
        "scaling_evidence": str(args.gate.resolve()),
        "solver_fingerprint": report["solver_fingerprint"],
        "teacher_checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "camera_source": args.camera_source,
        "student_inputs": args.student_inputs if args.mode == "student" else None,
        "teacher_action_history": cfg.teacher_action_history,
        "source_checkpoint_metadata": checkpoint_info,
        "runtime_identity": report["runtime_identity"],
        "environment_configuration": to_dict(cfg),
        "runner_configuration": runner_config(run_cfg),
        "scope": "held-needle primitive; no articulated dVRK, pickup, thread or knot",
        "training_completed": False,
        "evaluation_success_rate": None,
    }
    # Class/callback references are stored by qualified repr; numerical options
    # and physical configuration remain ordinary JSON values.
    metadata = json.loads(json.dumps(metadata, default=repr))
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    started = time.perf_counter()
    with launch_simulation(cfg, {"visualizer": ["none"], "device": args.device}):
        env = RslRlVecEnvWrapper(SutureEnv(cfg), clip_actions=1.0)
        runner = None
        try:
            if args.mode == "student":
                from isaaclab_suturebot.checkpoints import stereo_observation_metadata, validate_student_camera

                metadata["camera"] = stereo_observation_metadata(
                    env.unwrapped.renderer.camera.metadata(),
                    cfg.stereo_history,
                )
                validate_student_camera(checkpoint_info, metadata["camera"])
            runner_class = DistillationRunner if args.mode == "student" else OnPolicyRunner
            runner = runner_class(env, runner_config(run_cfg), log_dir=str(output), device=args.device)
            if args.checkpoint:
                runner.load(str(args.checkpoint))
            metadata["iteration_start"] = int(runner.current_learning_iteration)
            # Periodic RSL checkpoints rely on this sidecar, including after
            # an abrupt process exit that cannot execute the finalizer.
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            runner.learn(args.iterations, init_at_random_ep_len=False)
            metadata["training_completed"] = True
            metadata["iterations_completed"] = args.iterations
            metadata["iterations_completed_this_run"] = args.iterations
            metadata["iteration_end"] = int(runner.current_learning_iteration)
            runner.save(str(output / "model_final.pt"), infos=metadata)
        except KeyboardInterrupt:
            metadata["training_interrupted"] = True
            metadata["training_completed"] = False
            if runner is not None:
                metadata["iteration_end"] = int(runner.current_learning_iteration)
                # RSL stores the last iteration index, initially also zero;
                # it cannot distinguish interruption before/after update zero.
                # Count fully logged updates separately and avoid inventing an
                # exact completion count if interrupted during an update/log.
                metadata["iterations_completed_this_run"] = None
                metadata["iterations_logged_this_run"] = int(
                    runner.logger.tot_timesteps // (args.num_envs * args.steps_per_env)
                )
                checkpoint = output / "model_interrupted.pt"
                runner.save(str(checkpoint), infos=metadata)
                print(json.dumps({"checkpoint": str(checkpoint), "training_completed": False, "interrupted": True}))
            raise
        finally:
            metadata["wall_seconds"] = time.perf_counter() - started
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            env.close()
    print(json.dumps({"checkpoint": str(output / "model_final.pt"), "training_completed": True}))


if __name__ == "__main__":
    main()
