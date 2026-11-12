"""Measure genuine finite-force needle insertion; this is not policy evaluation."""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import warp as wp
from newton_solver_suturebot.examples._needle_insertion_drive import ramp_distance
from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig


def pose_at(plan, angle):
    radial = np.cos(angle) * plan["radial"] + np.sin(angle) * plan["tangent"]
    tangent = -np.sin(angle) * plan["radial"] + np.cos(angle) * plan["tangent"]
    rotation = np.column_stack((radial, tangent, plan["axis"])) @ plan["local_basis"].T
    q = np.asarray(wp.quat_from_matrix(wp.mat33(*rotation.astype(np.float32).reshape(-1))), dtype=float)
    return np.r_[plan["center"] - rotation @ plan["arc_center_local"], q]


def action_to(old, target, config):
    rotation = np.asarray(wp.quat(*target[3:]) * wp.quat_inverse(wp.quat(*old[3:])), dtype=float)
    if rotation[3] < 0:
        rotation = -rotation
    sine = np.linalg.norm(rotation[:3])
    rotvec = rotation[:3] * 2 * np.arctan2(sine, rotation[3]) / max(sine, 1e-12)
    raw = np.r_[(target[:3] - old[:3]) / config.translation_step, rotvec / config.rotation_step]
    if np.max(np.abs(raw)) > 1 + 1e-5:
        raise RuntimeError(f"Action exceeds normalized limit: {raw}")
    return np.clip(raw, -1, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--frames", type=int, default=340)
    parser.add_argument("--output", default="/tmp/suture_contact_report.json")
    parser.add_argument("--needle-solver", default="partitioned")
    parser.add_argument("--reset-timing", action="store_true")
    args = parser.parse_args()
    config = SutureSceneConfig(needle_solver=args.needle_solver)
    report = {
        "config": dataclasses.asdict(config),
        "envs": args.envs,
        "frames": args.frames,
        "scope": "Actual finite-force Cartesian action reference trajectory; no state overwrites",
    }
    started = time.perf_counter()
    rows = []
    with ParallelSutureScenes(config, num_envs=args.envs, log_dir=f"/tmp/suture_contact_{args.envs}_logs") as scenes:
        initial = scenes.observe()
        geometry = scenes.geometry()
        plan = geometry["insertion_plan"]
        observations = initial
        print(
            "initialized",
            time.perf_counter() - started,
            "plan",
            plan["initial_angle"],
            plan["finish_angle"],
            "passages",
            plan["expected_passages"],
            flush=True,
        )
        report["initialization_s"] = time.perf_counter() - started
        for frame in range(args.frames):
            angle = min(
                plan["initial_angle"] + ramp_distance((frame + 1) * config.frame_dt, 0.003) / plan["radius"],
                plan["finish_angle"],
            )
            target = pose_at(plan, angle)
            actions = np.array([action_to(o["target_pose"], target, config) for o in observations])
            now = time.perf_counter()
            observations = scenes.step(actions)
            elapsed = time.perf_counter() - now
            rows.append(
                {
                    "frame": frame,
                    "wall_s": elapsed,
                    "statuses": [o["diagnostics"]["status"] for o in observations],
                    "entries": [o["diagnostics"]["entry_count"] for o in observations],
                    "exits": [o["diagnostics"]["exit_count"] for o in observations],
                    "force_N": [o["diagnostics"]["maximum_interface_force_N"] for o in observations],
                }
            )
            if frame % 20 == 0 or any(o["diagnostics"]["failure_reason"] is not None for o in observations):
                print(
                    frame,
                    round(elapsed, 3),
                    [
                        (
                            o["diagnostics"]["status"],
                            o["diagnostics"]["entry_count"],
                            o["diagnostics"]["exit_count"],
                            o["diagnostics"]["failure_reason"],
                        )
                        for o in observations
                    ],
                    flush=True,
                )
            if any(o["diagnostics"]["failure_reason"] is not None for o in observations):
                break
        report["rows"] = rows
        report["final"] = [o["diagnostics"] for o in observations]
        report["measured_env_steps_per_s"] = len(rows) * args.envs / sum(row["wall_s"] for row in rows)
        report["all_finite"] = all(
            np.isfinite(o["tissue_positions"]).all() and np.isfinite(o["needle_pose"]).all() for o in observations
        )
        report["all_entered"] = all(o["diagnostics"]["entry_count"] > 0 for o in observations)
        report["all_exited"] = all(o["diagnostics"]["exit_count"] > 0 for o in observations)
        report["all_failure_free"] = all(o["diagnostics"]["failure_reason"] is None for o in observations)
        if args.reset_timing:
            before = scenes.observe()
            times = []
            for _ in range(3):
                now = time.perf_counter()
                reset = scenes.reset([0])[0]
                times.append(time.perf_counter() - now)
                assert reset["diagnostics"]["entry_count"] == 0 and reset["diagnostics"]["physical_time_s"] == 0
                np.testing.assert_array_equal(reset["needle_pose"], initial[0]["needle_pose"])
                np.testing.assert_array_equal(reset["tissue_positions"], initial[0]["tissue_positions"])
            after = scenes.observe()
            for old, new in zip(before[1:], after[1:], strict=True):
                np.testing.assert_array_equal(new["needle_pose"], old["needle_pose"])
                np.testing.assert_array_equal(new["tissue_positions"], old["tissue_positions"])
                assert new["diagnostics"] == old["diagnostics"]
            now = time.perf_counter()
            scenes.reset()
            all_reset = time.perf_counter() - now
            report["reset"] = {
                "selected_scene_wall_s": times,
                "all_scenes_wall_s": all_reset,
                "after_contact_restored_initial_exactly": True,
                "unselected_states_and_history_unchanged": True,
            }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "RESULT",
        args.output,
        report["measured_env_steps_per_s"],
        report["all_entered"],
        report["all_exited"],
        report["all_failure_free"],
        flush=True,
    )
