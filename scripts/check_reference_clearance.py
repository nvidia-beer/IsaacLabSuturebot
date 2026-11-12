"""Check the actual final needle capsule chain against the full deformed pad on CPU.

This validates a geometric reference's final physical state, not learned-policy
success or clearance throughout its trajectory. No simulator or GPU is started.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# Re-export the original script helpers for existing callers and archive tests.
from isaaclab_suturebot.clearance import (
    active_reference_indices,
    quaternion_normalization_bound,
)
from isaaclab_suturebot.clearance import (
    closed_surface as closed_surface,
)
from isaaclab_suturebot.clearance import (
    determinants as determinants,
)
from isaaclab_suturebot.clearance import (
    indexed_cells as indexed_cells,
)
from isaaclab_suturebot.clearance import (
    sample_shaft as sample_shaft,
)
from isaaclab_suturebot.clearance import (
    shaft_clearance as shaft_clearance,
)


def check_archive(data, report, *, spacing=0.00014):
    """Return a certificate, rejecting malformed or nonfinite archive inputs."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Sample spacing must be finite and positive")
    if report.get("controller") != "geometric_reference" or report.get("learned_policy") is not False:
        raise ValueError("Expected a geometric-reference report, not learned-policy evidence")
    rest, reference = np.asarray(data["tissue_rest_positions"]), np.asarray(data["reference_positions"])
    line = np.asarray(data["needle_centerline"])
    positions, velocities = np.asarray(data["tissue_positions"]), np.asarray(data["tissue_velocities"])
    poses, twists = np.asarray(data["needle_poses"]), np.asarray(data["needle_velocities"])
    count = report["num_envs"]
    if not isinstance(count, int) or count < 1:
        raise ValueError("Expected a positive number of recorded scenes")
    for name, values in (("rest", rest), ("reference", reference), ("centerline", line)):
        if values.ndim != 2 or values.shape[1] != 3 or len(values) < 2:
            raise ValueError(f"Invalid {name} point array")
    expected = (count, len(rest), 3)
    if (
        positions.shape != expected
        or velocities.shape != expected
        or poses.shape != (count, 7)
        or twists.shape != (count, 6)
    ):
        raise ValueError("State array shapes do not match the recorded scenes and tissue")
    if positions.dtype.kind != "f":
        raise ValueError("Tissue state must retain its floating-point simulation dtype")
    if not all(np.isfinite(value).all() for value in (rest, reference, line, positions, velocities, poses, twists)):
        raise ValueError("Nonfinite geometry or accepted state cannot be certified")
    radius = float(data["needle_radius"])
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Needle capsule radius must be finite and positive")
    tets = indexed_cells(data, "tissue_tetrahedra", 4, len(rest))
    faces = indexed_cells(data, "reference_triangles", 3, len(reference))
    closed_surface(faces)
    reference_volumes = determinants(rest, tets)
    if np.any(reference_volumes <= 0):
        raise ValueError("Reference tetrahedra must have positive volume")
    fixed = np.asarray(data["fixed_particle_indices"])
    if fixed.ndim != 1 or fixed.dtype.kind not in "iu" or np.any(fixed < 0) or np.any(fixed >= len(rest)):
        raise ValueError("Invalid fixed-particle indices")
    active_ids = active_reference_indices(rest, reference)
    if any(len(report[key]) != count for key in ("final_diagnostics", "first_success_step", "first_failure_step")):
        raise ValueError("Report history count does not match the archived scenes")
    samples, maximum_gap = sample_shaft(line, spacing)
    results = []
    for index in range(count):
        full = reference.copy()
        full[active_ids] = positions[index]
        triangles = full[faces]
        if np.any(
            np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) <= 0
        ):
            raise ValueError("Degenerate deformed surface cannot establish winding or clearance")
        quat = poses[index, 3:].astype(float)
        norm = np.linalg.norm(quat)
        if abs(norm - 1) > 1e-5:
            raise ValueError("Needle orientation must be a unit quaternion")
        normalization = quaternion_normalization_bound(quat, float(np.linalg.norm(line, axis=1).max()))
        quat /= norm
        points = (
            poses[index, :3]
            + samples
            + 2 * quat[3] * np.cross(quat[:3], samples)
            + 2 * np.cross(quat[:3], np.cross(quat[:3], samples))
        )
        distance, clearance, winding = shaft_clearance(points, triangles, radius, maximum_gap)
        clearance -= normalization
        diagnostics = report["final_diagnostics"][index]
        length = float(diagnostics["engaged_track_length_m"])
        actual_time = float(diagnostics["physical_time_s"])
        if not np.isfinite([length, actual_time]).all() or min(length, actual_time) < 0:
            raise ValueError("Invalid engagement length or physical time")
        row = {
            "env_id": index,
            "finite": True,
            "minimum_tet_volume_ratio": float(
                np.min(determinants(positions[index].astype(float), tets) / reference_volumes)
            ),
            "fixed_vertices_exact": bool(np.array_equal(positions[index, fixed], rest[fixed].astype(positions.dtype))),
            "minimum_sample_centerline_surface_distance_m": distance,
            "capsule_surface_clearance_lower_bound_m": clearance,
            "quaternion_normalization_displacement_bound_m": normalization,
            "tip_full_pad_winding_number": winding,
            "full_shaft_outside_certified": bool(abs(winding) < 0.5 and clearance > 0),
            "engaged_track_length_m": length,
            "interaction_status": diagnostics["status"],
            "failure_reason": diagnostics["failure_reason"],
            "linear_speed_m_per_s": float(np.linalg.norm(twists[index, :3])),
            "angular_speed_rad_per_s": float(np.linalg.norm(twists[index, 3:])),
            "physical_time_s": actual_time,
            "first_success_step": report["first_success_step"][index],
            "first_failure_step": report["first_failure_step"][index],
        }
        success_step = row["first_success_step"]
        row["passed"] = bool(
            row["minimum_tet_volume_ratio"] > 0
            and row["fixed_vertices_exact"]
            and row["full_shaft_outside_certified"]
            and length < 1e-5
            and diagnostics["status"] == "outside"
            and diagnostics["failure_reason"] is None
            and isinstance(success_step, int)
            and not isinstance(success_step, bool)
            and 0 < success_step <= report["physical_steps"]
            and row["first_failure_step"] is None
            and row["linear_speed_m_per_s"] < 0.01
            and np.isclose(actual_time, report["physical_duration_s"], rtol=1e-9, atol=1e-6)
        )
        results.append(row)
    return {
        "schema_version": 1,
        "scope": "Final physical state under a geometric reference; not learned-policy success or trajectory clearance",
        "first_success_step_scope": "Recorded task bookkeeping; geometric clearance is certified only at the archived final state",
        "method": "Closed full-pad surface; exact sampled point/triangle distance after quaternion normalization minus capsule radius, half the maximum sample gap, raw-quaternion displacement allowance, and 1 nm numerical margin; winding identifies the outside component.",
        "needle_radius_m": radius,
        "maximum_sample_spacing_m": maximum_gap,
        "samples": len(samples),
        "physical_duration_s": report["physical_duration_s"],
        "solver_fingerprint": report["solver_fingerprint"],
        "scenes": results,
        "all_passed": all(row["passed"] for row in results),
    }


def check_provenance(data, report, archive_digest):
    if "metadata_json" in data:
        metadata = json.loads(str(data["metadata_json"]))
        if metadata.get("schema_version") != 1 or report.get("final_state", {}).get("sha256") != archive_digest:
            raise ValueError("State archive hash/schema does not match its recording report")
        for key in ("solver_fingerprint", "physical_steps", "controller", "learned_policy"):
            if metadata[key] != report[key]:
                raise ValueError(f"Archive/report mismatch: {key}")
        if metadata["env_ids"] != list(range(report["num_envs"])):
            raise ValueError("Archive scene ordering does not match the report")
        times = [item["physical_time_s"] for item in report["final_diagnostics"]]
        if metadata["physical_times_s"] != times:
            raise ValueError("Archive times do not match final diagnostics")
        return "State-file SHA256 and embedded metadata match the recording report"
    # Compatibility for the first successful extraction artifact, captured
    # before --save-final-state existed. Its final trace includes exact poses.
    trace = report.get("trace", [])
    if (
        not trace
        or trace[-1]["step"] != report["physical_steps"]
        or not np.array_equal(np.asarray(trace[-1]["needle_poses"]), data["needle_poses"])
    ):
        raise ValueError("Legacy archive needs a matching final-step pose trace")
    return "Legacy archive: exact final poses match trace; no original full-state file hash was recorded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="Recorder's .final_state.npz file")
    parser.add_argument("--report", type=Path, required=True, help="Matching recorder JSON")
    parser.add_argument(
        "--output", type=Path, required=True, help="Certificate JSON; exit status is 1 if any scene fails"
    )
    parser.add_argument("--sample-spacing", type=float, default=0.00014, help="Maximum polyline sampling gap in metres")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text())
        digest = hashlib.sha256(args.state.read_bytes()).hexdigest()
        with np.load(args.state, allow_pickle=False) as data:
            provenance = check_provenance(data, report, digest)
            certificate = check_archive(data, report, spacing=args.sample_spacing)
        certificate.update(
            archive=str(args.state), recording_report=str(args.report), archive_sha256=digest, provenance=provenance
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(certificate, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot certify archive: {error}\n")
    print(
        f"{sum(item['passed'] for item in certificate['scenes'])}/{len(certificate['scenes'])} scenes passed: {args.output}"
    )
    return 0 if certificate["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
