"""CPU nominal extraction frustum screening; no rollout, rendering or visibility proof."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def screen_capsules(points, intrinsics, width, height, radius):
    """Screen capsule endpoints against a zero-skew OpenGL pinhole frustum.

    A capsule is the Minkowski sum of its straight segment and a radius ball.
    Its signed margin to each normalized frustum plane is therefore the smaller
    endpoint margin minus its radius. This covers the whole connected chain at
    each sampled pose, but does not cover unsampled intermediate poses.
    """
    points, k = np.asarray(points, dtype=float), np.asarray(intrinsics, dtype=float)
    if points.ndim != 3 or points.shape[2] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite [phase, centerline endpoint, xyz] camera coordinates")
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.allclose(k, [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]])
    ):
        raise ValueError("Expected finite zero-skew pinhole intrinsics")
    if not np.isfinite(radius) or min(width, height) < 2 or min(k[0, 0], k[1, 1], radius) <= 0:
        raise ValueError("Image dimensions, focal lengths and capsule radius must be positive")
    depth = -points[..., 2]
    if np.any(depth <= radius):
        raise ValueError("A sampled needle capsule crosses or lies behind the optical plane")
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    u, v = fx * points[..., 0] / depth + cx, cy - fy * points[..., 1] / depth
    # Image-coordinate center bounds are conservative relative to pixel edges.
    planes = np.array([[fx, 0, -cx], [-fx, 0, -(width - 1 - cx)], [0, -fy, -cy], [0, fy, -(height - 1 - cy)]])
    margins = points @ (planes / np.linalg.norm(planes, axis=1, keepdims=True)).T - radius
    return {
        "centerline_u_range": [float(u.min()), float(u.max())],
        "centerline_v_range": [float(v.min()), float(v.max())],
        "depth_range_m": [float(depth.min()), float(depth.max())],
        "sampled_phases": len(points),
        "sampled_phases_with_capsule_outside_frustum": int(np.count_nonzero(np.any(margins < 0, axis=(1, 2)))),
        "minimum_capsule_side_plane_margin_m": float(margins.min()),
        "end_centerline_u_range": [float(u[-1].min()), float(u[-1].max())],
        "end_centerline_v_range": [float(v[-1].min()), float(v[-1].max())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-report", type=Path, required=True)
    parser.add_argument("--plan-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1001)
    args = parser.parse_args()
    if args.samples < 2 or args.output.resolve() in (args.camera_report.resolve(), args.plan_report.resolve()):
        parser.error("Use at least two phases and a separate output path")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from newton_solver_suturebot import NeedleGeometry

    from isaaclab_suturebot import reference

    reports = [json.loads(path.read_text()) for path in (args.camera_report, args.plan_report)]
    camera = reports[0]["camera"]
    if (
        camera["camera_order"] != ["left", "right"]
        or camera["optical_convention"] != "opengl"
        or np.any(camera["opencv_distortion"])
    ):
        raise ValueError("This probe requires left/right, OpenGL, undistorted cameras")
    needle = NeedleGeometry.load()
    for report in reports:
        if report["runtime_identity"]["assets"]["files"]["needle/needle.usda"] != sha256(needle.asset_path):
            raise ValueError("Current authored needle differs from the recorded camera/plan assets")
    plan = {
        key: np.asarray(value) if isinstance(value, list) else value
        for key, value in reports[1]["insertion_plan"].items()
    }
    start, end = float(plan["initial_angle"]), float(plan["finish_angle"] + needle.span)
    poses = [reference.pose_at(plan, phase) for phase in np.linspace(start, end, args.samples)]
    points = np.stack([Rotation.from_quat(pose[3:]).apply(needle.centerline) + pose[:3] for pose in poses])
    eyes = {}
    for index, eye in enumerate(camera["camera_order"]):
        pose = np.asarray(camera["poses_camera_to_world_xyzw"][index])
        # Quaternions are interpreted as unit rotations; no renderer is invoked.
        local = (points - pose[:3]) @ Rotation.from_quat(pose[3:]).as_matrix()
        eyes[eye] = screen_capsules(
            local, camera["intrinsics"][index], camera["width"], camera["height"], needle.thickness
        )
    report = {
        "schema_version": 1,
        "scope": "CPU nominal-plan frustum screen only; not physical rollout, occlusion, pixel-level recognizability or feedback observability",
        "continuous_phase_coverage_proven": False,
        "capsule_screen": "entire capsule chain against four normalized side planes at each sampled pose; positive optical depth; image centers [0,width-1] x [0,height-1]",
        "quaternion_convention": "xyzw normalized unit rotations; OpenGL +X right, +Y up, -Z forward",
        "arc_initial_rad": start,
        "arc_end_rad": end,
        "arc_span_rad": end - start,
        "shaft_span_rad": needle.span,
        "capsule_radius_m": needle.thickness,
        "arc_path_length_m": float((end - start) * plan["radius"]),
        "camera": camera,
        "eyes": eyes,
        "inputs": {str(path): sha256(path) for path in (args.camera_report, args.plan_report, needle.asset_path)},
        "source_sha256": {
            "probe": sha256(__file__),
            "reference.py": sha256(reference.__file__),
            "needle_geometry": sha256(inspect.getfile(NeedleGeometry)),
        },
        "libraries": {"numpy": np.__version__, "scipy": scipy.__version__},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "eyes": eyes}))


if __name__ == "__main__":
    main()
