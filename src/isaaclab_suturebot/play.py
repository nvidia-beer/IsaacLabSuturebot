"""Inspect one learned policy in a native Newton window; this is not evaluation."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--control-mode",
        choices=("free_needle", "physical_grasp"),
        help="Fresh runs default to physical_grasp; checkpoints restore their recorded control task",
    )
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--controller", choices=("teacher", "student"), default="student")
    result.add_argument("--stage", choices=("approach", "insert", "exit", "extract"), default="exit")
    result.add_argument("--num-envs", type=int, default=1, help="Interactive playback supports exactly one world")
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    result.add_argument(
        "--steps", type=int, help="Stop earlier after this many control steps; always stop at first episode end"
    )
    result.add_argument("--episode-seconds", type=float, help="Default: 14 for extraction, 12 otherwise")
    result.add_argument("--seed", type=int, default=123)
    result.add_argument(
        "--reset-position-noise",
        type=float,
        help="Initial position noise in meters; established stage defaults otherwise",
    )
    result.add_argument("--camera-source", choices=("auto", "recording"), default="auto")
    result.add_argument(
        "--render-appearance",
        choices=("surgical", "minimal"),
        help="Fresh runs default to surgical; student checkpoints restore their recorded appearance",
    )
    result.add_argument("--student-inputs", choices=("stereo", "stereo-command"), default="stereo")
    result.add_argument("--screenshot", type=Path, help="Optional PNG of the last displayed native viewport")
    return result


def validate_options(args):
    from isaaclab_suturebot.reset_options import reset_position_noise

    if args.num_envs != 1:
        raise ValueError(
            "Interactive playback supports exactly one world; use headless evaluation/video for eight worlds"
        )
    if args.steps is not None and args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.episode_seconds is None:
        args.episode_seconds = 14.0 if args.stage == "extract" else 12.0
    if not math.isfinite(args.episode_seconds) or args.episode_seconds <= 0:
        raise ValueError("Episode duration must be finite and positive")
    if args.seed < 0:
        raise ValueError("Seed must be nonnegative")
    if args.screenshot is not None and (
        args.screenshot.suffix.lower() != ".png" or args.screenshot.resolve() == args.checkpoint.resolve()
    ):
        raise ValueError("Screenshot must be a separate .png file")
    return reset_position_noise(args.stage, args.reset_position_noise)


def main():
    args = parser().parse_args()
    reset_noise = validate_options(args)
    if not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "Interactive playback needs DISPLAY from a desktop session; use suturebot-evaluate --video headlessly"
        )
    from isaaclab_suturebot.checkpoints import (
        configure_camera,
        configure_control,
        configure_render_appearance,
        configure_teacher_observations,
        stereo_observation_metadata,
        validate_checkpoint,
        validate_student_camera,
    )
    from isaaclab_suturebot.scaling import validate_gate

    gate = validate_gate(args.gate, num_envs=1)
    if gate["device"] != args.device:
        raise ValueError("Benchmark the requested physics device before playback")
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

    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab_suturebot.playback import (
        fit_inspection_camera,
        inspection_points,
        run_inspection,
        save_inspection_screenshot,
    )
    from isaaclab_suturebot.student_initialization import verify_checkpoint_unchanged
    from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config, student_config
    from isaaclab_suturebot.tasks.env import SutureEnv
    from isaaclab_suturebot.tasks.env_cfg import SutureEnvCfg, SutureStereoEnvCfg

    cfg = SutureStereoEnvCfg() if args.controller == "student" else SutureEnvCfg()
    configure_control(cfg, checkpoint_info, control_mode=args.control_mode)
    configure_camera(cfg, checkpoint_info)
    configure_teacher_observations(cfg, checkpoint_info)
    configure_render_appearance(cfg, checkpoint_info, appearance=args.render_appearance)
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = 1, args.device, args.seed
    cfg.stage, cfg.camera_source = args.stage, args.camera_source
    cfg.scaling_report = str(args.gate.resolve())
    cfg.episode_length_s, cfg.reset_position_noise_m = args.episode_seconds, reset_noise
    cfg.worker_log_dir = str(Path("outputs/playback_workers") / str(os.getpid()))
    viewer_cfg = NewtonGLVisualizerCfg(
        class_type="isaaclab_suturebot.play_visualizer:InspectionVisualizer",
        window_width=1280,
        window_height=720,
        world_spacing=(0.0, 0.0, 0.0),
        max_visible_envs=1,
        randomly_sample_visible_envs=False,
        streaming_view=False,
        enable_picking=False,
        enable_live_plots=False,
    )
    cfg.sim.visualizer_cfgs = [viewer_cfg]
    print(
        f"Inspection only: {args.controller} {args.stage}, checkpoint SHA256 {checkpoint_info['validated_checkpoint_sha256']}"
    )
    with launch_simulation(cfg, {"visualizer": ["newton_gl"], "device": args.device}):
        base = SutureEnv(cfg)
        env = base
        try:
            env = RslRlVecEnvWrapper(base, clip_actions=1.0)
            observations = env.get_observations()
            if cfg.stereo:
                camera = stereo_observation_metadata(
                    base.renderer.camera.metadata(), cfg.stereo_history, appearance=base.renderer.appearance_metadata()
                )
                validate_student_camera(checkpoint_info, camera)
            run_cfg = student_config(args.student_inputs) if args.controller == "student" else StatePPORunnerCfg()
            run_cfg.seed, run_cfg.device = args.seed, args.device
            runner_class = DistillationRunner if args.controller == "student" else OnPolicyRunner
            runner = runner_class(env, runner_config(run_cfg), log_dir=None, device=args.device)
            verify_checkpoint_unchanged(args.checkpoint, checkpoint_info)
            runner.load(str(args.checkpoint))
            verify_checkpoint_unchanged(args.checkpoint, checkpoint_info)
            policy = runner.get_inference_policy(device=args.device)
            if len(base.sim.visualizers) != 1:
                raise RuntimeError("Playback requires exactly one initialized Newton visualizer")
            visualizer = base.sim.visualizers[0]
            points = inspection_points(base.geometry, base.snapshots[0], args.stage)
            base.sim.set_camera_view(
                *fit_inspection_camera(
                    points,
                    width=viewer_cfg.window_width,
                    height=viewer_cfg.window_height,
                    focal_length=viewer_cfg.focal_length,
                )
            )
            base.sim.render()
            try:
                outcome = run_inspection(env, policy, observations, steps=args.steps or base.max_episode_length + 2)
            except KeyboardInterrupt:
                print("Inspection interrupted; closing the viewer and physical worker.")
                return
            if args.screenshot is not None:
                if save_inspection_screenshot(visualizer, args.screenshot):
                    print(f"Native viewport screenshot: {args.screenshot}")
                else:
                    print("Screenshot skipped because the viewer was closed.")
            print(
                f"Inspection stopped: {outcome['stop_reason']}; {outcome['control_steps']} control steps. No evaluation result recorded."
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
