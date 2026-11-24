"""Record live parallel needle/tissue physics under geometric reference control.

This is a physical reachability demonstration, not a learned policy. Every
left/right image is rendered from the same accepted simulation state. The
recording never resets successful scenes or substitutes source-video pixels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def json_value(value):
    """Keep raw diagnostics JSON compatible, including absent/nonfinite errors."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def frame_grid(pixels, snapshots, *, step, frame_dt, columns=2):
    """Show both optical views of each scene, with evidence labels outside RGB."""
    count, eyes, height, width, channels = pixels.shape
    if eyes != 2 or channels != 3 or pixels.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB observations with shape [world, 2, height, width, 3]")
    columns = min(columns, count)
    rows = math.ceil(count / columns)
    banner, label = 36, 20
    canvas = Image.new("RGB", (2 * width * columns, banner + (height + label) * rows), (15, 18, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), "GEOMETRIC REFERENCE - NOT A LEARNED POLICY", fill=(255, 215, 110))
    draw.text((8, 20), f"{count} live physical scenes | t = {step * frame_dt:.3f} s | step {step}", fill="white")
    for index, pair in enumerate(pixels):
        x = (index % columns) * 2 * width
        y = banner + (index // columns) * (height + label)
        status = str(snapshots[index]["diagnostics"].get("status", "unknown"))
        draw.text((x + 4, y + 3), f"Scene {index} LEFT | {status}", fill="white")
        draw.text((x + width + 4, y + 3), f"Scene {index} RIGHT", fill="white")
        canvas.paste(Image.fromarray(pair[0]), (x, y + label))
        canvas.paste(Image.fromarray(pair[1]), (x + width, y + label))
    # H.264 yuv420p needs even dimensions; padding does not resize observations.
    if canvas.width % 2 or canvas.height % 2:
        padded = Image.new("RGB", (canvas.width + canvas.width % 2, canvas.height + canvas.height % 2))
        padded.paste(canvas, (0, 0))
        canvas = padded
    return np.asarray(canvas)


def save_final_state(path, geometry, snapshots, *, solver_fingerprint, physical_steps):
    """Archive accepted state and geometry without serializing Python objects."""
    arrays = {
        "needle_poses": np.stack([item["needle_pose"] for item in snapshots]),
        "needle_velocities": np.stack([item["needle_velocity"] for item in snapshots]),
        "tissue_positions": np.stack([item["tissue_positions"] for item in snapshots]),
        "tissue_velocities": np.stack([item["tissue_velocities"] for item in snapshots]),
    }
    arrays.update(
        {
            key: geometry[key]
            for key in (
                "needle_centerline",
                "needle_radius",
                "tissue_rest_positions",
                "tissue_tetrahedra",
                "tissue_triangles",
                "reference_positions",
                "reference_triangles",
                "fixed_particle_indices",
            )
        }
    )
    arrays["metadata_json"] = np.asarray(
        json.dumps(
            {
                "schema_version": 1,
                "controller": "geometric_reference",
                "learned_policy": False,
                "solver_fingerprint": solver_fingerprint,
                "physical_steps": physical_steps,
                "env_ids": [item["env_id"] for item in snapshots],
                "physical_times_s": [item["diagnostics"]["physical_time_s"] for item in snapshots],
            },
            allow_nan=False,
        )
    )
    path = Path(path)
    np.savez_compressed(path, **arrays)
    return {"path": str(path), "schema_version": 1, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument(
        "--frames", type=int, default=300, help="Physical control steps; the initial state is also saved."
    )
    parser.add_argument(
        "--fps", type=float, default=60, help="Playback rate before stride; 60 preserves real simulation time."
    )
    parser.add_argument(
        "--stride", type=int, default=2, help="Render every Nth physical step; MP4 rate is fps / stride."
    )
    parser.add_argument("--width", type=int, default=192, help="Each eye's width in pixels.")
    parser.add_argument("--height", type=int, default=144, help="Each eye's height in pixels.")
    parser.add_argument("--columns", type=int, default=2, help="Scene pairs per grid row.")
    parser.add_argument("--stage", choices=("approach", "insert", "exit", "extract"), default="extract")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--render-appearance",
        choices=("surgical", "minimal"),
        default="surgical",
        help="Surgical adds presentation tools and one-way live thread; minimal preserves the earlier image style.",
    )
    parser.add_argument("--gate", type=Path, default=Path("outputs/scaling.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/reference/reference.mp4"))
    parser.add_argument(
        "--save-final-state",
        action="store_true",
        help="Also save accepted needle/tissue arrays and geometry for the CPU whole-shaft clearance check.",
    )
    parser.add_argument(
        "--recording-cameras", action="store_true", help="Use fitted native dVRK optical poses, not source pixels."
    )
    args = parser.parse_args(argv)
    if min(args.num_envs, args.frames, args.stride, args.width, args.height, args.columns) < 1:
        parser.error("Scene count, steps, stride, image size and columns must be positive.")
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("fps must be finite and positive.")
    if args.frames < args.stride:
        parser.error("frames must include at least one stride after the initial image.")
    if args.output.suffix.lower() != ".mp4":
        parser.error("output must be an .mp4 file.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg is required to encode the video.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new filename.")
    if args.save_final_state and args.output.with_suffix(".final_state.npz").exists():
        parser.error("Final-state archive already exists; choose a new output filename.")

    from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

    from isaaclab_suturebot.curriculum import TaskProgress
    from isaaclab_suturebot.reference import ReferenceController
    from isaaclab_suturebot.rendering import StereoCamera, StereoRenderer
    from isaaclab_suturebot.scaling import validate_gate

    config = SutureSceneConfig(device=args.device, reset_position_noise_m=0.0007 if args.stage == "approach" else 0)
    gate = validate_gate(args.gate, num_envs=args.num_envs, config=config, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ParallelSutureScenes(config, num_envs=args.num_envs, log_dir=args.output.with_suffix(".workers")) as pool:
        geometry, snapshots = pool.geometry(), pool.observe()
        camera = None
        if args.recording_cameras:
            from isaaclab_suturebot.data import load_recording

            recording = load_recording()
            camera = StereoCamera.from_recording(
                recording,
                width=args.width,
                height=args.height,
                world_from_recording=np.linalg.inv(np.asarray(recording.manifest["phantom"]["T_world_from_native"])),
            )
        renderer = StereoRenderer(
            geometry,
            args.num_envs,
            camera=camera,
            width=args.width,
            height=args.height,
            device=args.device,
            appearance=args.render_appearance,
        )
        controller = ReferenceController(geometry, config, args.stage)
        progress = TaskProgress(args.num_envs, stage=args.stage, geometry=geometry)
        pixels = renderer.render(snapshots)
        frame = frame_grid(pixels, snapshots, step=0, frame_dt=config.frame_dt, columns=args.columns)
        output_height, output_width = frame.shape[:2]
        trace = []
        first_success_step = [None] * args.num_envs
        first_failure_step = [None] * args.num_envs
        captured = 1
        # Build the MP4 privately; expose it only after successful encoding.
        with tempfile.TemporaryDirectory(prefix="suture-reference-", dir=args.output.parent) as temporary:
            video = Path(temporary) / "reference.mp4"
            log_path = args.output.with_suffix(".ffmpeg.log")
            with log_path.open("wb") as log:
                encoder = subprocess.Popen(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-nostdin",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s:v",
                        f"{output_width}x{output_height}",
                        "-r",
                        str(args.fps / args.stride),
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "19",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(video),
                    ],
                    stdin=subprocess.PIPE,
                    stderr=log,
                )
                try:
                    encoder.stdin.write(frame.tobytes())
                    Image.fromarray(frame).save(args.output.with_suffix(".initial.png"))
                    for step in range(1, args.frames + 1):
                        actions = controller(snapshots)
                        snapshots = pool.step(actions)
                        # Presentation dynamics receive every accepted state;
                        # video sampling must not skip needle/tissue motion.
                        renderer.advance_visuals(snapshots)
                        _, _, metrics = progress.update(snapshots, actions)
                        for index in range(args.num_envs):
                            if metrics["success"][index] and first_success_step[index] is None:
                                first_success_step[index] = step
                            if metrics["failure"][index] and first_failure_step[index] is None:
                                first_failure_step[index] = step
                        if step % args.stride == 0:
                            pixels = renderer.render(snapshots)
                            frame = frame_grid(
                                pixels, snapshots, step=step, frame_dt=config.frame_dt, columns=args.columns
                            )
                            encoder.stdin.write(frame.tobytes())
                            captured += 1
                            trace.append(
                                {
                                    "step": step,
                                    "physical_time_s": step * config.frame_dt,
                                    "actions": actions,
                                    "metrics": metrics,
                                    "needle_poses": [item["needle_pose"] for item in snapshots],
                                    "event_counts": [
                                        len(item["diagnostics"].get("interaction_events", [])) for item in snapshots
                                    ],
                                }
                            )
                        if step % 60 == 0:
                            print(f"Reference: {step}/{args.frames} steps, {captured} video frames", flush=True)
                    encoder.stdin.close()
                    if encoder.wait(timeout=60) != 0:
                        raise RuntimeError(f"ffmpeg failed; inspect {log_path}")
                except BaseException:
                    encoder.kill()
                    encoder.wait(timeout=10)
                    raise
            video.replace(args.output)

        # The last state can follow the final sampled video frame by < stride steps.
        final_pixels = renderer.render(snapshots)
        Image.fromarray(
            frame_grid(final_pixels, snapshots, step=args.frames, frame_dt=config.frame_dt, columns=args.columns)
        ).save(args.output.with_suffix(".final.png"))
        report = {
            "controller": "geometric_reference",
            "learned_policy": False,
            "scope": "held needle insertion/extraction physics; no robot articulation, grasp dynamics or coupled suture thread",
            "stage": args.stage,
            "num_envs": args.num_envs,
            "physical_steps": args.frames,
            "physical_duration_s": args.frames * config.frame_dt,
            "configuration": asdict(config),
            "encoded_frames": captured,
            "encoded_fps": args.fps / args.stride,
            "playback_speed_relative_to_physics": args.fps * config.frame_dt,
            "camera": renderer.camera.metadata(),
            "render_appearance": renderer.appearance_metadata(),
            "render_scene": renderer.scene_metadata(),
            "renderer_diagnostics": renderer.diagnostics(),
            "source_video_pixels_used": False,
            "gate": str(args.gate.resolve()),
            "solver_fingerprint": gate["solver_fingerprint"],
            "first_success_step": first_success_step,
            "first_failure_step": first_failure_step,
            "final_diagnostics": [item["diagnostics"] for item in snapshots],
            "trace": trace,
            "wall_seconds": time.perf_counter() - start,
        }
        if args.save_final_state:
            report["final_state"] = save_final_state(
                args.output.with_suffix(".final_state.npz"),
                geometry,
                snapshots,
                solver_fingerprint=gate["solver_fingerprint"],
                physical_steps=args.frames,
            )
        args.output.with_suffix(".json").write_text(json.dumps(json_value(report), indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output} and raw physical event evidence {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
