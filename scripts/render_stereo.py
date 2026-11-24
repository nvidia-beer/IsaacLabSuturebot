"""Render and verify eight live physical scenes through left and right cameras."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import warp as wp
from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig
from PIL import Image

from isaaclab_suturebot.rendering import StereoCamera, StereoRenderer


def _json_value(value):
    """Portable metadata; nonfinite diagnostics remain explicit rather than invalid JSON."""
    if dataclasses.is_dataclass(value):
        return _json_value(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite_float": str(value)}
    if isinstance(value, Path):
        return str(value)
    return value


def _geometry_tree(value, key, arrays):
    """Preserve every geometry field without storing pickle/object arrays in the NPZ."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError(f"Object array is not supported in geometry: {key}")
        arrays[key] = value
        return {"npz_array": key}
    if dataclasses.is_dataclass(value):
        return _geometry_tree(dataclasses.asdict(value), key, arrays)
    if isinstance(value, dict):
        return {str(name): _geometry_tree(item, f"{key}/{name}", arrays) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_geometry_tree(item, f"{key}/{index}", arrays) for index, item in enumerate(value)]
    return _json_value(value)


def _save_images(images, output, stem):
    mosaic = np.concatenate([np.concatenate(pair, axis=1) for pair in images], axis=0)
    Image.fromarray(mosaic).save(output / f"{stem}.png")
    for eye, name in enumerate(("left", "right")):
        Image.fromarray(images[0, eye]).save(output / f"{stem}_env0_{name}.png")


def _save_state(path, geometry, history, camera, appearance, scene, diagnostics):
    arrays = {"schema_version": np.array(2)}
    tree = _geometry_tree(geometry, "geometry", arrays)
    arrays["geometry_tree_json"] = np.array(json.dumps(tree, allow_nan=False))
    # Keep the original standalone keys for existing inspection tools.
    for key in ("tissue_rest_positions", "tissue_triangles", "needle_centerline", "needle_radius", "ready_pose"):
        arrays[key] = np.asarray(geometry[key])
    for key in ("tissue_positions", "needle_pose"):
        arrays[f"render_history_{key}"] = np.stack([np.stack([obs[key] for obs in frame]) for frame in history])
        arrays[key] = arrays[f"render_history_{key}"][-1]
    arrays["render_history_reset_count"] = np.array([[obs["reset_count"] for obs in frame] for frame in history])
    arrays["render_history_physical_time_s"] = np.array(
        [[obs["diagnostics"]["physical_time_s"] for obs in frame] for frame in history], dtype=np.float64
    )
    arrays["reset_count"] = arrays["render_history_reset_count"][-1]
    arrays["physical_time_s"] = arrays["render_history_physical_time_s"][-1]
    arrays["render_history_metadata_json"] = np.array(
        json.dumps(
            _json_value(
                [
                    [
                        {key: value for key, value in obs.items() if key not in ("tissue_positions", "needle_pose")}
                        for obs in frame
                    ]
                    for frame in history
                ]
            ),
            allow_nan=False,
        )
    )
    arrays["camera_poses"] = np.asarray(camera["poses_camera_to_world_xyzw"])
    arrays["camera_intrinsics"] = np.asarray(camera["intrinsics"])
    for key, value in (("camera", camera), ("appearance", appearance), ("scene", scene), ("diagnostics", diagnostics)):
        arrays[f"{key}_metadata_json"] = np.array(json.dumps(_json_value(value), allow_nan=False))
    np.savez_compressed(path, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--render-appearance", choices=("surgical", "minimal"), default="surgical")
    parser.add_argument("--control-mode", choices=("physical_grasp", "free_needle"), default="physical_grasp")
    parser.add_argument("--output", type=Path, default=Path("outputs/stereo"))
    parser.add_argument("--recording-cameras", action="store_true", help="Use fitted native dVRK optical pair.")
    args = parser.parse_args()
    if min(args.num_envs, args.width, args.height) < 1 or args.steps < 0:
        parser.error("Scene count and image dimensions must be positive; steps must be nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    config = SutureSceneConfig(device=args.device, control_mode=args.control_mode)
    started = time.perf_counter()
    physics_seconds, render_times = 0.0, []
    with ParallelSutureScenes(config, num_envs=args.num_envs, log_dir=args.output / "workers") as pool:
        initial = pool.observe()
        geometry = pool.geometry()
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
        wp.synchronize_device(args.device)
        setup_seconds = time.perf_counter() - started

        def render(snapshot):
            wp.synchronize_device(args.device)
            begin = time.perf_counter()
            pixels = renderer.render(snapshot)
            wp.synchronize_device(args.device)
            render_times.append(time.perf_counter() - begin)
            return pixels

        current = initial
        history = [initial]
        first = final = render(initial)
        _save_images(first, args.output, "initial")
        actions = np.zeros((args.num_envs, config.action_dimension), dtype=np.float32)
        actions[:, 0] = np.linspace(-1, 1, args.num_envs)
        for step in range(args.steps):
            begin = time.perf_counter()
            # Let the finite jaws close, then ramp the Cartesian command. A
            # sudden target velocity can legitimately slip a frictional grip.
            ramp = np.clip((step - 12) / 24, 0, 1) if args.control_mode == "physical_grasp" else 1.0
            current = pool.step(actions * (ramp * ramp * (3 - 2 * ramp)))
            if any(item["diagnostics"]["task_status"] == "failed" for item in current):
                raise RuntimeError("Physical scene failed during stereo recording; inspect worker diagnostics")
            physics_seconds += time.perf_counter() - begin
            # Every accepted frame reaches the visual thread, including its reset/time metadata.
            history.append(current)
            final = render(current)
        _save_images(final, args.output, "final")
        appearance = renderer.appearance_metadata()
        camera_metadata = {**renderer.camera.metadata(), "render_appearance": appearance}
        scene_metadata, diagnostics = renderer.scene_metadata(), renderer.diagnostics()
        _save_state(
            args.output / "render_state.npz",
            geometry,
            history,
            camera_metadata,
            appearance,
            scene_metadata,
            diagnostics,
        )
        report = {
            "schema_version": 2,
            "num_envs": args.num_envs,
            "control_mode": args.control_mode,
            "physical_steps": args.steps,
            "shape": list(final.shape),
            "camera": camera_metadata,
            "render_appearance": appearance,
            "scene": scene_metadata,
            "renderer_diagnostics": diagnostics,
            "mean_left_right_absolute_difference": np.abs(final[:, 0].astype(float) - final[:, 1])
            .mean(axis=(1, 2, 3))
            .tolist(),
            "changed_pixel_channels_per_world": np.count_nonzero(first != final, axis=(1, 2, 3, 4)).tolist(),
            "visible_hit_pixels_per_world": np.count_nonzero(renderer.depth() > 0, axis=(1, 2, 3)).tolist(),
            "render_seconds": render_times[-1],
            "timing": {
                "setup_seconds": setup_seconds,
                "physics_step_seconds": physics_seconds,
                "physics_step_calls": args.steps,
                "render_seconds_total": sum(render_times),
                "render_calls": len(render_times),
                "initial_render_seconds": render_times[0],
                "final_render_seconds": render_times[-1],
                "render_seconds_each": render_times,
                "scope": "Physics is timed around pool.step. Physical-grasp thread dynamics run in workers; rendering only consumes their accepted state. Legacy free-needle rendering includes its visual thread. Image/archive writes are excluded.",
            },
            "state_archive": {
                "path": "render_state.npz",
                "snapshots": len(history),
                "geometry_index": "geometry_tree_json; npz_array entries name exact array keys; config is serialized as dataclass fields",
                "replay": "Recreate geometry and renderer from metadata. Physical-grasp snapshots include actual thread centreline and all rigid body poses in render_history_metadata_json, so rendering a saved frame does not integrate dynamics. Legacy visual-thread rendering requires ordered history.",
            },
            "images": {
                "initial_mosaic": "initial.png",
                "final_mosaic": "final.png",
                "env0_initial_left": "initial_env0_left.png",
                "env0_initial_right": "initial_env0_right.png",
                "env0_final_left": "final_env0_left.png",
                "env0_final_right": "final_env0_right.png",
            },
            "actual_current_simulation_geometry": True,
            "physical_geometry_scope": geometry["scope"],
            "recorded_video_used_as_observation": False,
        }
    report["timing"]["wall_seconds_including_output_and_worker_cleanup"] = time.perf_counter() - started
    text = json.dumps(_json_value(report), indent=2, allow_nan=False)
    (args.output / "report.json").write_text(text + "\n")
    print(text)
    if any(x == 0 for x in report["visible_hit_pixels_per_world"]):
        raise RuntimeError("Camera misses a scene; inspect camera registration and report.json.")


if __name__ == "__main__":
    main()
