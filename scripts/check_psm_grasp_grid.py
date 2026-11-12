"""Bounded CPU-only fixed-grasp search; no trajectory, registration, or limit fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/psm_grasp_grid.json"))
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("Output must end in .json")
    script = Path(__file__).with_name("check_psm_trace_ik.py")
    script_sha = hashlib.sha256(script.read_bytes()).hexdigest()
    trace_sha = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    directory = args.output.with_suffix("")
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PXR_WORK_THREAD_LIMIT="1",
    )
    fractions = [0.25, 0.5, 0.75]
    rolls = list(range(-180, 180, 30))
    results = []
    start = time.monotonic()
    for fraction in fractions:
        for roll in rolls:
            remaining = 300 - (time.monotonic() - start)
            if remaining <= 1:
                break
            output = directory / f"fraction{fraction:.2f}_roll{roll:+04d}.json"
            command = [
                sys.executable,
                str(script),
                "--trace",
                str(args.trace.resolve()),
                "--output",
                str(output.resolve()),
                "--grasp-fraction",
                str(fraction),
                "--grasp-roll-degrees",
                str(roll),
                "--grip-distance",
                ".006",
                "--position-tolerance",
                ".0001",
                "--orientation-tolerance",
                ".01",
            ]
            item = {"fraction_tip_to_tail": fraction, "roll_degrees": roll, "report": str(output), "status": "failed"}
            with output.with_suffix(".log").open("w") as log:
                try:
                    result = subprocess.run(
                        command, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=remaining, check=False
                    )
                    item["returncode"] = result.returncode
                    if result.returncode == 0:
                        report = json.loads(output.read_text())
                        if report["script_sha256"] != script_sha or report["trace_sha256"] != trace_sha:
                            raise ValueError("IK implementation or trace changed during the fixed grid")
                        for key in (
                            "frames",
                            "frames_within_ik_tolerances",
                            "all_frames_within_ik_tolerances",
                            "maximum_position_error_m",
                            "maximum_orientation_error_rad",
                            "maximum_rcm_axis_error_m",
                            "minimum_limit_margin_per_joint",
                            "maximum_coordinate_rate_per_joint",
                        ):
                            item[key] = report[key]
                        item["status"] = "complete"
                        item["report_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
                except subprocess.TimeoutExpired:
                    item["status"] = "budget_exhausted"
            results.append(item)
            print(
                f"{len(results)}/36: fraction={fraction}, roll={roll}, frames within tolerances={item.get('frames_within_ik_tolerances', 'unavailable')}",
                flush=True,
            )
    if (
        hashlib.sha256(script.read_bytes()).hexdigest() != script_sha
        or hashlib.sha256(args.trace.read_bytes()).hexdigest() != trace_sha
    ):
        raise ValueError("IK implementation or trace changed during the fixed grid")
    complete = [item for item in results if item["status"] == "complete"]
    best = sorted(
        complete,
        key=lambda item: (
            -item["frames_within_ik_tolerances"],
            item["maximum_orientation_error_rad"],
            item["maximum_position_error_m"],
        ),
    )
    report = {
        "schema_version": 1,
        "scope": "Offline PSM1 kinematic feasibility only; no physical grasp, dynamics, collision checks or articulated suturing",
        "prespecified_grid": {
            "grasp_fractions": fractions,
            "roll_degrees": rolls,
            "grip_distance_m": 0.006,
            "position_tolerance_m": 0.0001,
            "orientation_tolerance_rad": 0.01,
        },
        "cpu_thread_environment": {
            key: environment[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "PXR_WORK_THREAD_LIMIT",
            )
        },
        "trace_sha256": trace_sha,
        "ik_script_sha256": script_sha,
        "grid_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "wall_seconds": time.monotonic() - start,
        "requested_candidates": 36,
        "completed_candidates": len(complete),
        "all_candidates_completed": len(complete) == 36,
        "candidates_reaching_every_recorded_pose": sum(item["all_frames_within_ik_tolerances"] for item in complete),
        "ranking": "Most frames within fixed tolerances, then lowest maximum orientation and position errors; not dynamic feasibility",
        "best_candidate": best[0] if best else None,
        "candidates": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
