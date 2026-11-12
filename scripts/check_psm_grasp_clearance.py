"""Negative screening of an assumed grasp center against the unchanged rest pad."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_suturebot.clearance import closed_surface, shaft_clearance


def screen_points(points, vertices, faces):
    """Signed winding and nearest surface distance; no moving jaw/contact model."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Finite nonempty point coordinates are required")
    closed_surface(faces)
    triangles = np.asarray(vertices, dtype=float)[faces]
    distances, winding = [], []
    for point in points:
        # Duplicate a single point to reuse the closed-surface winding and
        # triangle-distance implementation. Radius/clearance output is unused.
        distance, _, number = shaft_clearance(np.stack((point, point)), triangles, 1e-12, 0)
        distances.append(distance)
        winding.append(number)
    return np.asarray(distances), np.asarray(winding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ik-report", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Override the original trace location, preserving its SHA-256")
    parser.add_argument("--output", type=Path, default=Path("outputs/psm_grasp_rest_screen.json"))
    args = parser.parse_args()
    report = json.loads(args.ik_report.read_text())
    trace = args.trace or Path(report["trace"])
    archive = args.ik_report.with_suffix(".npz")
    if not archive.exists():
        archive = Path(report["archive"]["path"])
    if args.output.suffix != ".json" or args.output.resolve() in {
        args.ik_report.resolve(),
        trace.resolve(),
        archive.resolve(),
    }:
        parser.error("Output must be a separate .json file")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if digest(trace) != report["trace_sha256"] or digest(archive) != report["archive"]["sha256"]:
        raise ValueError("Source trace or selected IK archive differs from the recorded identity")
    with np.load(trace, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"]))
    with np.load(archive, allow_pickle=False) as data:
        poses, steps, times = data["needle_poses"], data["control_steps"], data["physical_time_s"]
    import newton_solver_suturebot
    from newton_solver_suturebot import load_mesh_regions

    asset_directory = Path(newton_solver_suturebot.__file__).parent / "examples/assets/phantom_pad"
    identity = metadata["evaluation"]["runtime_identity"]["assets"]["files"]
    actual_hashes = {}
    for name, expected in identity.items():
        if name.startswith("phantom/"):
            actual_hashes[name] = digest(asset_directory / name.removeprefix("phantom/"))
            if actual_hashes[name] != expected:
                raise ValueError(f"Rest pad differs from the recorded simulation: {name}")
    if "phantom/phantom_regions.usd" not in actual_hashes:
        raise ValueError("Source trace lacks its phantom asset identity")
    mesh = load_mesh_regions(asset_directory / "phantom_regions.usd")
    point = np.asarray(report["grasp_assumption"]["point_needle_local_m"])
    points = Rotation.from_quat(poses[:, 3:]).apply(np.broadcast_to(point, (len(poses), 3))) + poses[:, :3]
    distances, winding = screen_points(points, mesh.vertices, mesh.exterior_surface_triangles)
    inside = np.abs(winding) > 0.5
    result = {
        "schema_version": 1,
        "scope": "Negative screening only: grasp center versus unchanged full REST pad; not actual jaw collisions or deformed contact replay",
        "ik_report_sha256": digest(args.ik_report),
        "ik_archive_sha256": digest(archive),
        "source_trace_sha256": digest(trace),
        "script_sha256": digest(Path(__file__)),
        "clearance_source_sha256": digest(Path(shaft_clearance.__code__.co_filename)),
        "phantom_files_sha256": actual_hashes,
        "frames": len(points),
        "frames_center_inside_rest_pad": int(inside.sum()),
        "inside_control_steps": steps[inside].tolist(),
        "first_inside_time_s": float(times[inside][0]) if inside.any() else None,
        "last_inside_time_s": float(times[inside][-1]) if inside.any() else None,
        "maximum_inside_depth_m": float(distances[inside].max()) if inside.any() else 0.0,
        "center_world_positions_m": points.tolist(),
        "surface_distances_m": distances.tolist(),
        "winding_numbers": winding.tolist(),
        "full_pad_triangles": len(mesh.exterior_surface_triangles),
        "full_pad_vertices": len(mesh.vertices),
        "physics_steps": 0,
        "actual_jaw_clearance_established": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if not isinstance(value, (list, dict))}, indent=2))


if __name__ == "__main__":
    main()
