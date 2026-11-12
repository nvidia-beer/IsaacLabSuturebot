"""Measure genuine finite-force needle insertion; this is not policy evaluation."""

import argparse
import dataclasses
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import warp as wp
from newton_solver_suturebot.examples._needle_insertion_drive import ramp_distance
from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

OBSERVED_RESET_FIELDS = ("needle_pose", "target_pose", "needle_velocity", "tissue_positions", "tissue_velocities")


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


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_report(path, report):
    """Replace a checkpoint atomically; failed writes leave its predecessor intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_value(report), indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _assert_reset_state(current, initial):
    assert current["diagnostics"]["entry_count"] == 0
    assert current["diagnostics"]["exit_count"] == 0
    assert current["diagnostics"]["physical_time_s"] == 0
    for key in OBSERVED_RESET_FIELDS:
        np.testing.assert_array_equal(current[key], initial[key])
    for key in ("failure_reason", "status"):
        if key in initial["diagnostics"] or key in current["diagnostics"]:
            assert key in initial["diagnostics"] and key in current["diagnostics"]
            assert current["diagnostics"][key] == initial["diagnostics"][key]


def benchmark(
    *, envs=1, frames=340, output="/tmp/suture_contact_report.json", needle_solver="partitioned", reset_timing=False
):
    if type(envs) is not int or envs < 1 or type(frames) is not int or frames < 1:
        raise ValueError("Scene and frame counts must be positive integers")
    config = SutureSceneConfig(needle_solver=needle_solver)
    report = {
        "schema_version": 1,
        "status": "running",
        "phase": "initialization",
        "physical_complete": False,
        "physical_passed": False,
        "completed_frames": 0,
        "config": dataclasses.asdict(config),
        "envs": envs,
        "frames": frames,
        "scope": "Actual finite-force Cartesian action reference trajectory; no state overwrites",
        "nonfinite_metadata_encoding": "null",
        "reset": {
            "requested": bool(reset_timing),
            "exact_state_scope": "Observed needle and commanded poses, needle velocity, tissue positions and velocities; no hidden solver-state equivalence claim",
            "compared_observation_fields": list(OBSERVED_RESET_FIELDS),
            "completed": False,
            "selected_scene_trials_requested": 3 if reset_timing else 0,
            "selected_scene_trials_completed": 0,
            "selected_scene_wall_s": [],
            "all_scenes_wall_s": None,
            "after_contact_restored_initial_exactly": None,
            "unselected_states_and_history_unchanged": None,
            "all_scenes_restored_initial_exactly": None,
        },
    }
    atomic_report(output, report)
    started = time.perf_counter()
    rows = []
    try:
        with ParallelSutureScenes(config, num_envs=envs, log_dir=f"/tmp/suture_contact_{envs}_logs") as scenes:
            initial = scenes.observe()
            geometry = scenes.geometry()
            plan = geometry["insertion_plan"]
            observations = initial
            report["initialization_s"] = time.perf_counter() - started
            print(
                "initialized",
                report["initialization_s"],
                "plan",
                plan["initial_angle"],
                plan["finish_angle"],
                "passages",
                plan["expected_passages"],
                flush=True,
            )
            report["phase"] = "physical_stepping"
            atomic_report(output, report)
            for frame in range(frames):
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
                report["completed_frames"] = len(rows)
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
            report["measured_seconds"] = sum(row["wall_s"] for row in rows)
            report["measured_env_steps_per_s"] = len(rows) * envs / report["measured_seconds"]
            report["all_finite"] = all(
                np.isfinite(o[key]).all()
                for o in observations
                for key in ("tissue_positions", "needle_pose", "tissue_velocities", "needle_velocity")
            )
            report["all_entered"] = all(o["diagnostics"]["entry_count"] > 0 for o in observations)
            report["all_exited"] = all(o["diagnostics"]["exit_count"] > 0 for o in observations)
            report["all_failure_free"] = all(o["diagnostics"]["failure_reason"] is None for o in observations)
            report["physical_complete"] = len(rows) == frames
            report["physical_passed"] = report["physical_complete"] and all(
                report[key] for key in ("all_finite", "all_entered", "all_exited", "all_failure_free")
            )
            report["phase"] = "physical_stepping_complete"
            # This checkpoint is the essential durability boundary: physical
            # throughput and final diagnostics survive any later reset failure.
            atomic_report(output, report)
            if reset_timing and report["physical_passed"]:
                reset_report = report["reset"]
                report["phase"] = "selected_resets"
                atomic_report(output, report)
                before = scenes.observe()
                for _ in range(3):
                    now = time.perf_counter()
                    reset = scenes.reset([0])[0]
                    elapsed = time.perf_counter() - now
                    _assert_reset_state(reset, initial[0])
                    reset_report["selected_scene_wall_s"].append(elapsed)
                    reset_report["selected_scene_trials_completed"] += 1
                    atomic_report(output, report)
                reset_report["after_contact_restored_initial_exactly"] = True
                after = scenes.observe()
                for old, new in zip(before[1:], after[1:], strict=True):
                    for key in OBSERVED_RESET_FIELDS:
                        np.testing.assert_array_equal(new[key], old[key])
                    assert new["diagnostics"] == old["diagnostics"]
                reset_report["unselected_states_and_history_unchanged"] = True
                report["phase"] = "all_scenes_reset"
                atomic_report(output, report)
                now = time.perf_counter()
                resets = scenes.reset()
                elapsed = time.perf_counter() - now
                assert len(resets) == len(initial)
                for reset, start in zip(resets, initial, strict=True):
                    _assert_reset_state(reset, start)
                reset_report["all_scenes_wall_s"] = elapsed
                reset_report["all_scenes_restored_initial_exactly"] = True
                reset_report["completed"] = True
                atomic_report(output, report)
            report["phase"] = "cleanup"
            atomic_report(output, report)
        report["phase"] = "finished"
        report["status"] = "complete" if report["physical_passed"] else "failed"
        atomic_report(output, report)
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        # A second interrupt or hard termination can prevent this final write;
        # the most recent atomic phase checkpoint remains independently valid.
        atomic_report(output, report)
        raise
    print(
        "RESULT",
        output,
        report["measured_env_steps_per_s"],
        report["all_entered"],
        report["all_exited"],
        report["all_failure_free"],
        report["status"],
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--frames", type=int, default=340)
    parser.add_argument("--output", default="/tmp/suture_contact_report.json")
    parser.add_argument("--needle-solver", default="partitioned")
    parser.add_argument("--reset-timing", action="store_true")
    args = parser.parse_args()
    report = benchmark(**vars(args))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
