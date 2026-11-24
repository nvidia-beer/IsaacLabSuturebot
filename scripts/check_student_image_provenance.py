#!/usr/bin/env python3
"""CPU ray-rendering probe of image inputs; synthetic geometry, no physics steps."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from isaaclab_suturebot.rendering import StereoRenderer


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe():
    vertices = np.array([[-0.02, -0.02, 0], [0.02, -0.02, 0], [0.02, 0.02, 0], [-0.02, 0.02, 0]], np.float32)
    geometry = {
        "tissue_rest_positions": vertices,
        "tissue_triangles": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
        "needle_centerline": np.array([[-0.008, 0, 0], [0, 0, 0.005], [0.008, 0, 0]], np.float32),
        "needle_radius": 0.0008,
    }
    observations = [
        {"tissue_positions": vertices.copy(), "needle_pose": np.array([0, 0, 0.007, 0, 0, 0, 1], np.float32)}
        for _ in range(2)
    ]
    # This probe archives the earlier selected student's minimal image path.
    # New presentation assets have their own appearance contract and tests.
    renderer = StereoRenderer(geometry, 2, width=64, height=48, device="cpu", appearance="minimal")
    baseline = renderer.render(observations)
    initial_cameras = renderer.camera.poses.copy()
    poisoned = copy.deepcopy(observations)
    for observation in poisoned:
        observation.update(
            target_pose=np.full(7, np.nan),
            entry_position=np.full(3, np.nan),
            exit_position=np.full(3, np.nan),
            teacher_state=np.full(43, np.nan),
            actions=np.full(6, np.nan),
            progress=np.nan,
            stage="extract",
            diagnostics={"status": "success", "engaged_track_length_m": -999},
        )
    ignored = renderer.render(poisoned)
    moved = copy.deepcopy(poisoned)
    moved[0]["needle_pose"][0] += 0.01
    needle_image = renderer.render(moved)
    deformed = copy.deepcopy(poisoned)
    deformed[0]["tissue_positions"][2, 2] += 0.01
    tissue_image = renderer.render(deformed)
    checks = {
        "unrendered_privileged_fields_bitwise_ignored": np.array_equal(baseline, ignored),
        "moving_world0_needle_changes_its_pixels": np.any(needle_image[0] != baseline[0]),
        "moving_world0_needle_preserves_world1_exactly": np.array_equal(needle_image[1], baseline[1]),
        "deforming_world0_tissue_changes_its_pixels": np.any(tissue_image[0] != baseline[0]),
        "deforming_world0_tissue_preserves_world1_exactly": np.array_equal(tissue_image[1], baseline[1]),
        "supplied_particle_positions_copied_exactly": np.array_equal(
            renderer.state.particle_q.numpy().reshape(2, -1, 3),
            np.array([item["tissue_positions"] for item in deformed]),
        ),
        "supplied_needle_poses_copied_exactly": np.array_equal(
            renderer.state.body_q.numpy(), np.array([item["needle_pose"] for item in deformed])
        ),
        "left_and_right_images_are_distinct": not np.array_equal(baseline[0, 0], baseline[0, 1]),
        "camera_poses_remain_fixed": np.array_equal(initial_cameras, renderer.camera.poses),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    root = Path(__file__).resolve().parents[1]
    source_paths = [
        "src/isaaclab_suturebot/rendering.py",
        "src/isaaclab_suturebot/physics.py",
        "src/isaaclab_suturebot/tasks/env.py",
        "src/isaaclab_suturebot/tasks/agents.py",
        "src/isaaclab_suturebot/stereo_history.py",
        "src/isaaclab_suturebot/replay_distillation.py",
        "third_party/newton-solver-suturebot/src/newton_solver_suturebot/parallel.py",
        "third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/example_fem_needle_insertion.py",
    ]
    return {
        "schema_version": 1,
        "probe_script_sha256": sha256(__file__),
        "source_sha256": {path: sha256(root / path) for path in source_paths},
        "dependencies": {name: version(name) for name in ("numpy", "newton", "warp-lang")},
        "device": "cpu",
        "image_shape": list(baseline.shape),
        "camera": renderer.camera.metadata(),
        "render_appearance": renderer.appearance_metadata(),
        "checks": checks,
        "passed": all(checks.values()),
        "scope": "Synthetic two-world ray-rendering probe; no physical workers, learned-policy inference, or task success evaluation",
        "static_target_framing_tested": False,
        "static_target_framing_scope": "Separate source audit: auto cameras use static insertion_plan.center and canonical ready_pose; this generic probe omits them",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("Output must be a JSON report")
    report = probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "output": str(args.output), "checks": report["checks"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
