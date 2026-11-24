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


def validate_student_guidance(mode, schedule, iterations):
    if schedule is None:
        return
    if mode != "student":
        raise ValueError("Teacher action guidance requires --mode student")
    warmup, decay = schedule
    if min(warmup, decay) < 0 or (warmup and not decay):
        raise ValueError("Teacher guidance needs nonnegative counts and a positive decay after warmup")
    if warmup + decay >= iterations:
        raise ValueError("Training must include updates after teacher guidance reaches zero")


def validate_guidance_checkpoint(schedule, checkpoint_metadata):
    if schedule is not None and checkpoint_metadata is not None and checkpoint_metadata.get("mode") == "student":
        raise ValueError(
            "An explicit --teacher-guidance schedule cannot reset a resumed student checkpoint. "
            "Omit the flag to inherit its schedule, or use a primary teacher checkpoint with "
            "--student-initial-checkpoint for a fresh schedule."
        )


def validate_replay_training_checkpoint(mode, enabled, checkpoint_metadata):
    """Replay snapshots omit the image buffers; never silently resume without them."""
    if enabled and mode != "student":
        raise ValueError("Replay distillation requires --mode student")
    if mode != "student" or not checkpoint_metadata or checkpoint_metadata.get("mode") != "student":
        return
    configuration = checkpoint_metadata.get("runner_configuration", {})
    algorithm = configuration.get("algorithm", {}) if isinstance(configuration, dict) else {}
    algorithm_class = algorithm.get("class_name", "") if isinstance(algorithm, dict) else ""
    replay_checkpoint = (
        checkpoint_metadata.get("validated_replay_distillation_payload", False)
        or "replay_distillation" in checkpoint_metadata
        or "ReplayTeacherDistillation" in str(algorithm_class)
    )
    if enabled or replay_checkpoint:
        raise ValueError(
            "Replay training cannot resume without its omitted image buffers. Use a primary teacher checkpoint "
            "and --student-initial-checkpoint for an explicit fresh weights-only run."
        )


def resolve_replay_capacities(enabled, expert_capacity=None, recent_capacity=None):
    """Keep omitted defaults distinct from explicit CLI options for ordinary runs."""
    if not enabled and (expert_capacity is not None or recent_capacity is not None):
        raise ValueError("Replay capacity options require --replay-distillation")
    capacities = tuple(2048 if value is None else value for value in (expert_capacity, recent_capacity))
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in capacities):
        raise ValueError("Replay expert and recent capacities must be positive integers")
    return capacities


def configure_replay_algorithm(run_cfg, *, enabled, seed, expert_capacity=2048, recent_capacity=2048):
    if not enabled:
        return
    expert_capacity, recent_capacity = resolve_replay_capacities(True, expert_capacity, recent_capacity)
    run_cfg.algorithm.class_name = "isaaclab_suturebot.replay_distillation:ReplayTeacherDistillation"
    for key, value in {
        "replay_expert_capacity": expert_capacity,
        "replay_recent_capacity": recent_capacity,
        "replay_batches": 32,
        "replay_batch_size": 32,
        "replay_seed": seed,
    }.items():
        setattr(run_cfg.algorithm, key, value)


def validate_replay_guidance(enabled, schedule):
    """An expert ring needs an explicit period of unblended teacher actions."""
    if enabled and (schedule is None or schedule[0] <= 0):
        raise ValueError(
            "Replay distillation requires --teacher-guidance with a positive warmup to populate "
            "its expert buffer before blending student actions."
        )


def update_student_training_metadata(metadata, algorithm):
    metadata["teacher_guidance"] = algorithm.guidance_metadata()
    if hasattr(algorithm, "replay_metadata"):
        metadata["replay_distillation"] = algorithm.replay_metadata()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("teacher", "student"), default="teacher")
    result.add_argument("--stage", choices=("approach", "insert", "exit", "extract"), default="approach")
    result.add_argument("--num-envs", type=int, default=8)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--iterations", type=int, default=1000)
    result.add_argument("--steps-per-env", type=int, default=32)
    result.add_argument(
        "--replay-distillation",
        action="store_true",
        help="Student-only: retain teacher trajectory images and train on mixed expert/recent replay minibatches",
    )
    result.add_argument(
        "--replay-expert-capacity",
        type=int,
        help="Expert replay capacity in world transitions (default: 2048); requires --replay-distillation",
    )
    result.add_argument(
        "--replay-recent-capacity",
        type=int,
        help="Recent replay capacity in world transitions (default: 2048); requires --replay-distillation",
    )
    result.add_argument(
        "--action-std",
        type=float,
        help="Teacher actor or student exploration std in [1e-6, 0.3], applied after loading",
    )
    result.add_argument(
        "--teacher-guidance",
        nargs=2,
        type=int,
        metavar=("WARMUP_UPDATES", "DECAY_UPDATES"),
        help="Student-only training assistance: teacher actions, then linear blending to student-only actions",
    )
    result.add_argument("--learning-rate", type=float, help="Teacher-only optimizer override, applied after loading")
    result.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Teacher-only checkpoint initialization: discard loaded optimizer moments, preserving model and groups",
    )
    result.add_argument(
        "--learning-rate-schedule", choices=("fixed", "adaptive"), help="Teacher-only PPO schedule override"
    )
    result.add_argument(
        "--freeze-observation-normalization",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Teacher-only: keep loaded actor/critic normalization fixed; inherit a resumed checkpoint's setting",
    )
    result.add_argument(
        "--control-mode",
        choices=("free_needle", "physical_grasp"),
        help="Fresh runs default to physical_grasp; checkpoints restore their recorded control task",
    )
    result.add_argument("--checkpoint", type=Path)
    result.add_argument(
        "--student-initial-checkpoint",
        type=Path,
        help="Explicit prior-student weights only; --checkpoint must remain the new stage's teacher",
    )
    result.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    result.add_argument("--output", type=Path)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument(
        "--reset-position-noise",
        type=float,
        help="Initial position perturbation in meters; default: 0.0007 for approach, 0 for other stages",
    )
    result.add_argument("--camera-source", choices=("auto", "recording"), default="auto")
    result.add_argument(
        "--render-appearance",
        choices=("surgical", "minimal"),
        help="Fresh runs default to surgical; student checkpoints restore their recorded appearance",
    )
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
    validate_replay_training_checkpoint(args.mode, args.replay_distillation, None)
    validate_student_guidance(args.mode, args.teacher_guidance, args.iterations)
    replay_expert_capacity, replay_recent_capacity = resolve_replay_capacities(
        args.replay_distillation, args.replay_expert_capacity, args.replay_recent_capacity
    )
    from isaaclab_suturebot.reset_options import reset_position_noise

    initial_position_noise = reset_position_noise(args.stage, args.reset_position_noise)
    from isaaclab_suturebot.training_options import (
        validate_action_std,
        validate_optimizer_reset,
        validate_teacher_optimization_options,
    )

    validate_action_std(args.action_std)
    validate_optimizer_reset(args.mode, requested=args.reset_optimizer, checkpoint=args.checkpoint)
    validate_teacher_optimization_options(
        args.mode,
        learning_rate=args.learning_rate,
        learning_rate_schedule=args.learning_rate_schedule,
        freeze_observation_normalization=args.freeze_observation_normalization,
    )
    if args.freeze_observation_normalization and args.checkpoint is None:
        raise ValueError("Freezing observation normalization requires --checkpoint with fitted statistics")
    if args.episode_seconds is None:
        args.episode_seconds = 14.0 if args.stage == "extract" else 8.0
    if args.mode == "student" and args.checkpoint is None:
        raise SystemExit("Stereo distillation requires --checkpoint from a trained state teacher")
    if args.student_initial_checkpoint is not None and args.mode != "student":
        raise SystemExit("--student-initial-checkpoint requires --mode student")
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
            render_appearance=args.render_appearance,
            control_mode=args.control_mode,
        )
        validate_guidance_checkpoint(args.teacher_guidance, checkpoint_info)
    validate_replay_training_checkpoint(args.mode, args.replay_distillation, checkpoint_info)
    validate_replay_guidance(args.replay_distillation, args.teacher_guidance)
    if args.mode == "teacher":
        from isaaclab_suturebot.training_options import resolve_teacher_normalization_freeze

        # Validate inherited metadata before creating any physics workers.
        resolve_teacher_normalization_freeze(args.freeze_observation_normalization, checkpoint_info)
    student_initial_info = None
    if args.student_initial_checkpoint is not None:
        from isaaclab_suturebot.student_initialization import validate_student_initial_checkpoint

        student_initial_info = validate_student_initial_checkpoint(
            args.student_initial_checkpoint,
            mode=args.mode,
            teacher_metadata=checkpoint_info,
            solver_fingerprint=report["solver_fingerprint"],
            runtime_identity=report["runtime_identity"],
            camera_source=args.camera_source,
            student_inputs=args.student_inputs,
        )

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config, student_config
    from isaaclab_suturebot.tasks.env import SutureEnv
    from isaaclab_suturebot.tasks.env_cfg import SutureEnvCfg, SutureStereoEnvCfg

    cfg = SutureStereoEnvCfg() if args.mode == "student" else SutureEnvCfg()
    from isaaclab_suturebot.checkpoints import (
        configure_camera,
        configure_control,
        configure_render_appearance,
        configure_teacher_observations,
    )

    configure_control(cfg, checkpoint_info, control_mode=args.control_mode)

    if student_initial_info is None:
        configure_camera(cfg, checkpoint_info, image_size=args.image_size, distance_scale=args.camera_distance_scale)
        configure_teacher_observations(cfg, checkpoint_info)
    else:
        from isaaclab_suturebot.student_initialization import configure_student_initialization

        configure_student_initialization(
            cfg,
            checkpoint_info,
            student_initial_info,
            image_size=args.image_size,
            distance_scale=args.camera_distance_scale,
        )
    configure_render_appearance(cfg, student_initial_info or checkpoint_info, appearance=args.render_appearance)
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
    cfg.stage, cfg.camera_source, cfg.episode_length_s = args.stage, args.camera_source, args.episode_seconds
    cfg.scaling_report = str(args.gate.resolve())
    cfg.reset_position_noise_m = initial_position_noise
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    output = prepare_output_directory(args.output or Path("logs") / f"{stamp}_{args.mode}_{args.stage}")
    cfg.worker_log_dir = str(output / "workers")
    run_cfg = student_config(args.student_inputs) if args.mode == "student" else StatePPORunnerCfg()
    configure_replay_algorithm(
        run_cfg,
        enabled=args.replay_distillation,
        seed=args.seed,
        expert_capacity=replay_expert_capacity,
        recent_capacity=replay_recent_capacity,
    )
    if args.mode == "teacher":
        from isaaclab_suturebot.training_options import configure_teacher_optimization

        configure_teacher_optimization(
            run_cfg, learning_rate=args.learning_rate, learning_rate_schedule=args.learning_rate_schedule
        )
    run_cfg.seed, run_cfg.device = args.seed, args.device
    run_cfg.num_steps_per_env, run_cfg.max_iterations = args.steps_per_env, args.iterations
    metadata = {
        "mode": args.mode,
        "control_mode": cfg.control_mode,
        "control_contract": configure_control(cfg, checkpoint_info, control_mode=args.control_mode),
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
        "scope": (
            "physical contact grasp with independently actuated gripper and needle; no full robot-arm controller or knot"
            if cfg.control_mode == "physical_grasp"
            else "legacy directly servoed needle primitive; no physical grasp"
        ),
        "training_completed": False,
        "evaluation_success_rate": None,
        "exploration": {"requested_action_std": args.action_std},
    }
    if args.mode == "teacher":
        metadata["teacher_optimization"] = {
            "requested_learning_rate": args.learning_rate,
            "requested_learning_rate_schedule": args.learning_rate_schedule,
            "requested_freeze_observation_normalization": args.freeze_observation_normalization,
            "requested_reset_optimizer": args.reset_optimizer,
        }
    if student_initial_info is not None:
        metadata["student_initial_checkpoint"] = str(args.student_initial_checkpoint.resolve())
        metadata["student_initial_checkpoint_metadata"] = student_initial_info
        metadata["student_initialization"] = {
            "method": "explicit_student_weights_only_curriculum_transfer",
            "source_stage": student_initial_info["stage"],
            "target_stage": args.stage,
            "student_checkpoint_sha256": student_initial_info["validated_checkpoint_sha256"],
            "teacher_checkpoint_sha256": checkpoint_info["validated_checkpoint_sha256"],
            "loaded_from_prior_student": ["student_model", "student_normalizer"],
            "teacher_source": "primary --checkpoint",
            "optimizer": "fresh",
            "iteration": "zero",
            "scope": "initialization only; no transferred success claim",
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
                    appearance=env.unwrapped.renderer.appearance_metadata(),
                )
                validate_student_camera(checkpoint_info, metadata["camera"])
                if student_initial_info is not None:
                    validate_student_camera(student_initial_info, metadata["camera"])
            runner_class = DistillationRunner if args.mode == "student" else OnPolicyRunner
            runner = runner_class(env, runner_config(run_cfg), log_dir=str(output), device=args.device)
            if args.checkpoint:
                if student_initial_info is not None:
                    from isaaclab_suturebot.student_initialization import verify_checkpoint_unchanged

                    verify_checkpoint_unchanged(args.checkpoint, checkpoint_info)
                runner.load(str(args.checkpoint))
                if student_initial_info is not None:
                    from isaaclab_suturebot.student_initialization import load_student_initial_weights

                    verify_checkpoint_unchanged(args.checkpoint, checkpoint_info)
                    load_student_initial_weights(runner, args.student_initial_checkpoint, student_initial_info)
            optimizer_reset = {}
            if args.mode == "teacher":
                from isaaclab_suturebot.training_options import apply_teacher_optimizer_reset

                optimizer_reset = apply_teacher_optimizer_reset(runner.alg, requested=args.reset_optimizer)
                metadata["teacher_optimization"].update(optimizer_reset)
            from isaaclab_suturebot.training_options import apply_exploration_options, exploration_checkpoint_metadata

            controlled_model = runner.alg.actor if args.mode == "teacher" else runner.alg.student
            metadata["exploration"] = apply_exploration_options(
                controlled_model,
                value=args.action_std,
                checkpoint_metadata=exploration_checkpoint_metadata(args.mode, checkpoint_info, student_initial_info),
            )
            metadata["exploration"]["controlled_model"] = "actor" if args.mode == "teacher" else "student"
            if args.mode == "teacher":
                from isaaclab_suturebot.training_options import (
                    apply_teacher_normalization_options,
                    apply_teacher_optimization_overrides,
                )

                metadata["teacher_optimization"] = apply_teacher_optimization_overrides(
                    runner.alg, learning_rate=args.learning_rate, learning_rate_schedule=args.learning_rate_schedule
                )
                metadata["teacher_optimization"].update(optimizer_reset)
                metadata["teacher_optimization"].update(
                    apply_teacher_normalization_options(
                        runner.alg,
                        requested=args.freeze_observation_normalization,
                        checkpoint_metadata=checkpoint_info,
                        checkpoint_loaded=args.checkpoint is not None,
                    )
                )
            else:
                if args.teacher_guidance is not None:
                    runner.alg.configure_guidance(*args.teacher_guidance)
                update_student_training_metadata(metadata, runner.alg)
                metadata["teacher_guidance_requested"] = args.teacher_guidance
            metadata["iteration_start"] = int(runner.current_learning_iteration)
            # Periodic RSL checkpoints rely on this sidecar, including after
            # an abrupt process exit that cannot execute the finalizer.
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            runner.learn(args.iterations, init_at_random_ep_len=False)
            metadata["training_completed"] = True
            metadata["iterations_completed"] = args.iterations
            metadata["iterations_completed_this_run"] = args.iterations
            metadata["iteration_end"] = int(runner.current_learning_iteration)
            if args.mode == "student":
                update_student_training_metadata(metadata, runner.alg)
            runner.save(str(output / "model_final.pt"), infos=metadata)
        except KeyboardInterrupt:
            metadata["training_interrupted"] = True
            metadata["training_completed"] = False
            if runner is not None:
                metadata["iteration_end"] = int(runner.current_learning_iteration)
                if args.mode == "student":
                    update_student_training_metadata(metadata, runner.alg)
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
            if args.mode == "student" and runner is not None:
                update_student_training_metadata(metadata, runner.alg)
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            env.close()
    print(json.dumps({"checkpoint": str(output / "model_final.pt"), "training_completed": True}))


if __name__ == "__main__":
    main()
