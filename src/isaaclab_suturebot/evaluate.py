"""Count exactly one episode per world for a learned policy or a reference control."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from isaaclab_suturebot.reset_options import reset_position_noise as evaluation_reset_position_noise


def terminal_outcome_fields(extras, index):
    """Use detached pre-reset evidence; never substitute returned reset states."""
    captured = extras.get("suturebot_terminal", {}).get(int(index), {})
    return {key: deepcopy(captured.get(key)) for key in ("terminal_evidence", "terminal_state")}


def freeze_completed_actions(actions, results):
    """Leave first episodes active and preserve any policy-owned output buffer."""
    if actions.ndim != 2 or actions.shape[0] != len(results) or actions.shape[1] not in (6, 7):
        raise ValueError("Evaluation actions must have shape [world,6 or 7]")
    frozen = actions.clone()
    finished = [index for index, result in enumerate(results) if result is not None]
    frozen[finished] = 0
    return frozen


def ablate_stereo_observations(observations, mode):
    """Replace the policy's stereo group without changing environment observations."""
    if mode == "none":
        return observations
    if mode not in ("blank", "swap"):
        raise ValueError("Stereo ablation must be none, blank, or swap")
    import torch

    pixels = observations["stereo_rgb"]
    if pixels.ndim != 4 or pixels.shape[1] < 6 or pixels.shape[1] % 6:
        raise ValueError("Stereo ablation requires [N,6*history,H,W] left/right RGB observations")
    result = observations.clone(recurse=False)
    if mode == "blank":
        result["stereo_rgb"] = torch.zeros_like(pixels)
    else:
        stack = pixels.reshape(pixels.shape[0], -1, 2, 3, *pixels.shape[-2:])
        result["stereo_rgb"] = stack.flip(2).reshape_as(pixels)
    return result


def evaluation_report(
    *,
    args,
    gate,
    checkpoint_info,
    environment_config,
    runner_config,
    camera,
    results,
    wall_seconds,
    interrupted=False,
    control_steps_completed=None,
    discarded_pending_trace=False,
    discarded_uncommitted_trace_steps=0,
):
    """Build a portable JSON record from actual evaluation configuration/evidence.

    The camera is absent for state/reference controllers because those runs do
    not render stereo observations. Class/callback values in configuration are
    preserved as repr strings, matching the training run metadata.
    """
    completed = sum(item is not None for item in results)
    successes = sum(item is not None and item["success"] for item in results)
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "controller": args.controller,
        "stage": args.stage,
        "control_mode": environment_config.get("control_mode", "free_needle"),
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "checkpoint_metadata": checkpoint_info,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "episodes": results,
        "episodes_completed": completed,
        "episodes_unknown": args.num_envs - completed,
        "unknown_env_ids": [index for index, item in enumerate(results) if item is None],
        "observed_successes": successes,
        "success_rate": successes / args.num_envs if completed == args.num_envs else None,
        "completed_episode_success_fraction": successes / completed if completed else None,
        "evaluation_completed": completed == args.num_envs and not interrupted,
        "evaluation_interrupted": interrupted,
        "interruption_reason": "KeyboardInterrupt during active evaluation" if interrupted else None,
        "control_steps_completed": control_steps_completed,
        "discarded_pending_trace_step": discarded_pending_trace,
        "discarded_uncommitted_trace_steps": discarded_uncommitted_trace_steps,
        "wall_seconds": wall_seconds,
        "scaling_evidence": str(args.gate.resolve()),
        "solver_fingerprint": gate["solver_fingerprint"],
        "runtime_identity": gate["runtime_identity"],
        "environment_configuration": environment_config,
        "runner_configuration": runner_config,
        "camera_source": args.camera_source,
        "stereo_ablation": args.stereo_ablation,
        "student_inputs": args.student_inputs if args.controller == "student" else None,
        "camera_observations_enabled": bool(environment_config["stereo"]),
        "camera": camera,
        "zero_actions_after_first_outcome": True,
        "terminal_state_capture": {
            "timing": "accepted post-action worker snapshot before DirectRLEnv selective reset",
            "pose_layout": "world position in meters, then quaternion xyzw",
            "velocity_layout": "world linear velocity m/s, then angular velocity rad/s",
            "terminal_mesh_archived": False,
            "clearance": "online task lower bound; not an independent terminal-mesh recomputation",
            "missing_or_nonfinite_measurements": None,
        },
        "scope": "held-needle primitive; no articulated dVRK, pickup, thread or knot",
    }
    return json.loads(json.dumps(report, default=repr, allow_nan=False))


def write_evaluation_artifacts(args, report, *, trace=None, trace_metadata=None, video_metadata=None):
    """Publish available evidence without depending on native-worker shutdown.

    A later video update reuses the already published numerical trace. Its embedded
    evaluation metadata remains the first report snapshot, with explicit timing.
    """
    if video_metadata is not None:
        report["video"] = video_metadata
    if trace_metadata is None and trace is not None:
        trace_metadata = trace.save(args.trace_output, report, allow_empty=report["evaluation_interrupted"])
    if trace_metadata is not None:
        report["trace"] = trace_metadata
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            "w", dir=args.output.parent, prefix=f".{args.output.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "report": str(args.output),
                "controller": args.controller,
                "stage": args.stage,
                "episodes_completed": report["episodes_completed"],
                "success_rate": report["success_rate"],
                "episodes_unknown": report["episodes_unknown"],
                "evaluation_interrupted": report["evaluation_interrupted"],
            },
            allow_nan=False,
        ),
        flush=True,
    )
    return trace_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("teacher", "student", "reference", "zero"), default="teacher")
    parser.add_argument(
        "--control-mode",
        choices=("free_needle", "physical_grasp"),
        help="Fresh runs default to physical_grasp; checkpoints restore their recorded control task",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stage", choices=("approach", "insert", "exit", "extract"), default="approach")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--reset-position-noise",
        type=float,
        help="Initial position perturbation in meters; default: 0.0007 for approach, 0 for other stages",
    )
    parser.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation.json"))
    parser.add_argument(
        "--trace-output", type=Path, help="Optional numerical state/action/outcome .npz archive; no images are stored"
    )
    parser.add_argument(
        "--video", type=Path, help="Optional student policy-input .mp4; samples every two control steps"
    )
    parser.add_argument("--episode-seconds", type=float, help="Default: 14 for extraction, 12 for other stages")
    parser.add_argument("--camera-source", choices=("auto", "recording"), default="auto")
    parser.add_argument(
        "--render-appearance",
        choices=("surgical", "minimal"),
        help="Fresh runs default to surgical; student checkpoints restore their recorded appearance",
    )
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--camera-distance-scale", type=float)
    parser.add_argument(
        "--student-inputs",
        choices=("stereo", "stereo-command"),
        default="stereo",
        help="Student observation contract; must match its checkpoint",
    )
    parser.add_argument(
        "--stereo-ablation",
        choices=("none", "blank", "swap"),
        default="none",
        help="Student diagnostic: blank both images or swap left/right while preserving any configured command inputs",
    )
    args = parser.parse_args()
    reset_position_noise = evaluation_reset_position_noise(args.stage, args.reset_position_noise)
    if args.episode_seconds is None:
        args.episode_seconds = 14.0 if args.stage == "extract" else 12.0
    if args.controller in ("teacher", "student") and args.checkpoint is None:
        raise SystemExit("Learned policy evaluation requires --checkpoint")
    if args.stereo_ablation != "none" and args.controller != "student":
        raise SystemExit("Stereo ablations require --controller student")
    if args.trace_output and (
        args.trace_output.suffix.lower() != ".npz" or args.trace_output.resolve() == args.output.resolve()
    ):
        raise SystemExit("Trace output must be a separate .npz file")
    ffmpeg = None
    if args.video:
        if args.controller != "student":
            raise SystemExit("Evaluation video requires --controller student")
        if args.video.suffix.lower() != ".mp4" or args.video.resolve() in {
            args.output.resolve(),
            args.checkpoint.resolve(),
            args.trace_output.resolve() if args.trace_output else None,
        }:
            raise SystemExit("Video output must be a separate .mp4 file")
        from isaaclab_suturebot.evaluation_video import require_ffmpeg

        ffmpeg = require_ffmpeg()
    from isaaclab_suturebot.scaling import validate_gate

    gate = validate_gate(args.gate, num_envs=args.num_envs)
    if gate["device"] != args.device:
        raise SystemExit("Benchmark this physics device before evaluating")
    checkpoint_info = None
    if args.checkpoint:
        from isaaclab_suturebot.checkpoints import validate_checkpoint

        checkpoint_info = validate_checkpoint(
            args.checkpoint,
            stage=args.stage,
            controller="student_evaluation" if args.controller == "student" else "teacher",
            solver_fingerprint=gate["solver_fingerprint"],
            runtime_identity=gate["runtime_identity"],
            camera_source=args.camera_source,
            student_inputs=args.student_inputs if args.controller == "student" else None,
            render_appearance=args.render_appearance,
            control_mode=args.control_mode,
        )

    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab_suturebot.reference import ReferenceController
    from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config, student_config
    from isaaclab_suturebot.tasks.env import SutureEnv
    from isaaclab_suturebot.tasks.env_cfg import SutureEnvCfg, SutureStereoEnvCfg

    cfg = SutureStereoEnvCfg() if args.controller == "student" else SutureEnvCfg()
    from isaaclab_suturebot.checkpoints import (
        configure_camera,
        configure_control,
        configure_render_appearance,
        configure_teacher_observations,
    )

    configure_control(cfg, checkpoint_info, control_mode=args.control_mode)

    configure_camera(cfg, checkpoint_info, image_size=args.image_size, distance_scale=args.camera_distance_scale)
    configure_teacher_observations(cfg, checkpoint_info)
    configure_render_appearance(cfg, checkpoint_info, appearance=args.render_appearance)
    if args.controller == "reference":
        from isaaclab_suturebot.control import require_free_needle

        require_free_needle(cfg.control_mode, operation="Reference evaluation")
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
    cfg.stage, cfg.camera_source = args.stage, args.camera_source
    cfg.scaling_report = str(args.gate.resolve())
    cfg.episode_length_s = args.episode_seconds
    cfg.reset_position_noise_m = reset_position_noise
    cfg.worker_log_dir = str(args.output.parent / "evaluation_workers")
    results = [None] * args.num_envs
    camera_metadata = None
    runner_configuration = None
    trace = None
    video = video_metadata = None
    interrupted = discarded_pending_trace = False
    discarded_uncommitted_trace_steps = 0
    control_steps_completed = 0
    if args.trace_output or args.video:
        from isaaclab_suturebot.evaluation_trace import EvaluationTrace, file_sha256

    if args.trace_output:
        trace = EvaluationTrace(args.num_envs, control_mode=cfg.control_mode)
    started = time.perf_counter()
    trace_metadata = None

    def publish(*, before_cleanup):
        nonlocal trace_metadata
        report = evaluation_report(
            args=args,
            gate=gate,
            checkpoint_info=checkpoint_info,
            environment_config=to_dict(cfg),
            runner_config=runner_configuration,
            camera=camera_metadata,
            results=results,
            wall_seconds=time.perf_counter() - started,
            interrupted=interrupted,
            control_steps_completed=control_steps_completed,
            discarded_pending_trace=discarded_pending_trace,
            discarded_uncommitted_trace_steps=discarded_uncommitted_trace_steps,
        )
        report["artifact_publication_timing"] = (
            "before_environment_cleanup" if before_cleanup else "after_environment_cleanup"
        )
        report["wall_seconds_scope"] = (
            "startup and evaluation through this report snapshot; excludes subsequent environment/context cleanup"
            if before_cleanup
            else "startup, evaluation, video finalization and environment/context cleanup through this report snapshot"
        )
        report["trace_embedded_evaluation_snapshot"] = (
            "first interrupted report before video finalization and cleanup; later JSON may update video/wall time"
            if before_cleanup
            else "completed report after environment/context cleanup"
        )
        trace_metadata = write_evaluation_artifacts(
            args, report, trace=trace, trace_metadata=trace_metadata, video_metadata=video_metadata
        )

    with launch_simulation(cfg, {"visualizer": ["none"], "device": args.device}):
        base = SutureEnv(cfg)
        env = RslRlVecEnvWrapper(base, clip_actions=1.0)
        try:
            obs = env.get_observations()
            if cfg.stereo:
                from isaaclab_suturebot.checkpoints import stereo_observation_metadata, validate_student_camera

                camera_metadata = stereo_observation_metadata(
                    base.renderer.camera.metadata(), cfg.stereo_history, appearance=base.renderer.appearance_metadata()
                )
                validate_student_camera(checkpoint_info, camera_metadata)
            if args.controller in ("teacher", "student"):
                runner_cfg = (
                    student_config(args.student_inputs) if args.controller == "student" else StatePPORunnerCfg()
                )
                runner_cfg.seed, runner_cfg.device = args.seed, args.device
                runner_configuration = runner_config(runner_cfg)
                runner_cls = DistillationRunner if args.controller == "student" else OnPolicyRunner
                runner = runner_cls(env, runner_configuration, log_dir=None, device=args.device)
                runner.load(str(args.checkpoint))
                if (trace is not None or args.video) and file_sha256(args.checkpoint) != checkpoint_info[
                    "validated_checkpoint_sha256"
                ]:
                    raise ValueError("Checkpoint changed between provenance validation and loading")
                policy = runner.get_inference_policy(device=args.device)
            reference = ReferenceController(base.geometry, base.pool.config, stage=args.stage)
            if args.video:
                from isaaclab_suturebot.evaluation_video import EvaluationVideo

                video = EvaluationVideo(
                    args.video,
                    num_envs=args.num_envs,
                    frame_dt=base.pool.config.frame_dt,
                    checkpoint=args.checkpoint,
                    stage=args.stage,
                    ablation=args.stereo_ablation,
                    ffmpeg=ffmpeg,
                )
            try:
                for step in range(base.max_episode_length + 2):
                    with torch.inference_mode():
                        if args.controller in ("teacher", "student"):
                            policy_observations = ablate_stereo_observations(obs, args.stereo_ablation)
                            if video is not None:
                                video.capture(policy_observations["stereo_rgb"], step=step, results=results)
                            actions = policy(policy_observations)
                        elif args.controller == "reference":
                            actions = torch.as_tensor(reference(base.snapshots), device=args.device)
                        else:
                            actions = torch.zeros((args.num_envs, cfg.action_space), device=args.device)
                        actions = freeze_completed_actions(actions, results)
                        if trace is not None:
                            trace.before_step(base.snapshots, obs["teacher_state"], actions.clamp(-1, 1))
                        step_started = time.perf_counter()
                        obs, rewards, dones, extras = env.step(actions)
                        step_wall_seconds = time.perf_counter() - step_started
                    metrics = extras["suturebot"]
                    if trace is not None:
                        trace.after_step(rewards, dones, extras["time_outs"], metrics)
                    completed_before = sum(item is not None for item in results)
                    for index in np.flatnonzero(dones.cpu().numpy()):
                        if results[index] is None:
                            results[index] = {
                                "env_id": int(index),
                                "steps": step + 1,
                                "success": bool(metrics["success"][index]),
                                "failure": bool(metrics["failure"][index]),
                                "timeout": bool(extras["time_outs"][index].item()),
                                "entry_error_m": finite_or_none(metrics["first_entry_error_m"][index]),
                                "exit_error_m": finite_or_none(metrics["final_exit_error_m"][index]),
                                **terminal_outcome_fields(extras, index),
                            }
                    control_steps_completed = step + 1
                    completed = sum(item is not None for item in results)
                    if (step + 1) % 60 == 0 or completed != completed_before:
                        print(
                            json.dumps(
                                {
                                    "evaluation_step": step + 1,
                                    "episodes_completed": completed,
                                    "successes": sum(item is not None and item["success"] for item in results),
                                    "step_wall_seconds": step_wall_seconds,
                                    "wall_seconds": time.perf_counter() - started,
                                }
                            ),
                            flush=True,
                        )
                    if all(item is not None for item in results):
                        break
            except KeyboardInterrupt:
                interrupted = True
                # Signals may arrive while copying terminal outcomes after a
                # returned step. Keep only the last wholly committed batch.
                results = [
                    item if item is None or item["steps"] <= control_steps_completed else None for item in results
                ]
                if trace is not None:
                    discarded_pending_trace, discarded_uncommitted_trace_steps = trace.retain_completed_steps(
                        control_steps_completed
                    )
                if video is not None:
                    video_metadata = {
                        "path": str(args.video.resolve()),
                        "published": False,
                        "evaluation_interrupted": True,
                        "reason": "Interrupted video finalization pending; numerical evidence published first",
                    }
                publish(before_cleanup=True)
            if video is not None:
                if interrupted:
                    try:
                        video_metadata = video.finish(results, interrupted=True)
                    except Exception as error:
                        # A missing/aborted encoder must not erase accepted numerical evidence.
                        video_metadata = {
                            "path": str(args.video.resolve()),
                            "published": False,
                            "evaluation_interrupted": True,
                            "reason": f"Interrupted video could not be finalized: {type(error).__name__}: {error}",
                        }
                else:
                    video_metadata = video.finish(results)
                if interrupted:
                    publish(before_cleanup=True)
        finally:
            try:
                if video is not None:
                    video.abort()
            finally:
                env.close()
    if not interrupted:
        publish(before_cleanup=False)

    if interrupted:
        raise SystemExit(130)


def finite_or_none(value):
    import math

    return float(value) if math.isfinite(value) else None


if __name__ == "__main__":
    main()
