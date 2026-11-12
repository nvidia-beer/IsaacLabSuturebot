"""Render and verify eight live physical scenes through left and right cameras."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

from isaaclab_suturebot.rendering import StereoCamera, StereoRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("outputs/stereo"))
    parser.add_argument("--recording-cameras", action="store_true", help="Use fitted native dVRK optical pair.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = SutureSceneConfig(device=args.device)
    with ParallelSutureScenes(config, num_envs=args.num_envs, log_dir=args.output / "workers") as pool:
        initial = pool.observe()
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
            pool.geometry(), args.num_envs, camera=camera, width=args.width, height=args.height, device=args.device
        )
        first = renderer.render(initial)
        renderer.save_preview(initial, args.output / "initial.png")
        actions = np.zeros((args.num_envs, 6), dtype=np.float32)
        actions[:, 0] = np.linspace(-1, 1, args.num_envs)
        for _ in range(args.steps):
            current = pool.step(actions)
        begin = time.perf_counter()
        final = renderer.render(current)
        render_seconds = time.perf_counter() - begin
        renderer.save_preview(current, args.output / "final.png")
        geometry = pool.geometry()
        np.savez_compressed(
            args.output / "render_state.npz",
            tissue_rest_positions=geometry["tissue_rest_positions"],
            tissue_triangles=geometry["tissue_triangles"],
            needle_centerline=geometry["needle_centerline"],
            needle_radius=geometry["needle_radius"],
            ready_pose=geometry["ready_pose"],
            tissue_positions=np.stack([obs["tissue_positions"] for obs in current]),
            needle_pose=np.stack([obs["needle_pose"] for obs in current]),
            camera_poses=renderer.camera.poses,
            camera_intrinsics=renderer.camera.intrinsics,
        )
        report = {
            "num_envs": args.num_envs,
            "shape": list(final.shape),
            "camera": renderer.camera.metadata(),
            "mean_left_right_absolute_difference": np.abs(final[:, 0].astype(float) - final[:, 1])
            .mean(axis=(1, 2, 3))
            .tolist(),
            "changed_pixel_channels_per_world": np.count_nonzero(first != final, axis=(1, 2, 3, 4)).tolist(),
            "visible_hit_pixels_per_world": np.count_nonzero(renderer.depth() > 0, axis=(1, 2, 3)).tolist(),
            "render_seconds": render_seconds,
            "actual_current_simulation_geometry": True,
            "recorded_video_used_as_observation": False,
        }
        if any(x == 0 for x in report["visible_hit_pixels_per_world"]):
            raise RuntimeError("Camera misses a physical scene; inspect camera registration.")
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
