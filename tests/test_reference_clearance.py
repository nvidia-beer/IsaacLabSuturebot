"""Adversarial geometry checks for the archived finite needle capsule chain."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"suturebot_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = load_script("check_reference_clearance")
check_archive, check_provenance = checker.check_archive, checker.check_provenance
save_final_state = load_script("record_reference").save_final_state


def archive_case():
    rest = 0.01 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    poses = np.array([[0.02, 0.02, 0.02, 0, 0, 0, 1]], dtype=np.float32)
    data = {
        "needle_poses": poses,
        "needle_velocities": np.zeros((1, 6), dtype=np.float32),
        "tissue_positions": rest[None].astype(np.float32),
        "tissue_velocities": np.zeros((1, 4, 3), dtype=np.float32),
        "needle_centerline": np.array([[0, 0, 0], [0.002, 0, 0]], dtype=float),
        "needle_radius": np.asarray(0.00028),
        "tissue_rest_positions": rest,
        "tissue_tetrahedra": np.array([[0, 1, 2, 3]], dtype=np.int32),
        "tissue_triangles": faces,
        "reference_positions": rest.copy(),
        "reference_triangles": faces.copy(),
        "fixed_particle_indices": np.array([0], dtype=np.int32),
    }
    report = {
        "controller": "geometric_reference",
        "learned_policy": False,
        "num_envs": 1,
        "physical_steps": 60,
        "physical_duration_s": 1.0,
        "solver_fingerprint": "test-geometry",
        "first_success_step": [40],
        "first_failure_step": [None],
        "final_diagnostics": [
            {"physical_time_s": 1.0, "engaged_track_length_m": 0.0, "status": "outside", "failure_reason": None}
        ],
        "trace": [{"step": 60, "needle_poses": poses.tolist()}],
    }
    return data, report


def test_clear_finite_capsule_chain_passes():
    data, report = archive_case()
    certificate = check_archive(data, report)
    assert certificate["all_passed"]
    assert certificate["scenes"][0]["capsule_surface_clearance_lower_bound_m"] > 0


def test_archive_clearance_accounts_for_raw_quaternion_normalization_error():
    data, report = archive_case()
    baseline = check_archive(data, report)["scenes"][0]["capsule_surface_clearance_lower_bound_m"]
    data["needle_poses"][0, 3:] *= 1 - 9e-6
    row = check_archive(data, report)["scenes"][0]
    raw = data["needle_poses"][0, 3:].astype(float)
    expected = 2 * np.linalg.norm(data["needle_centerline"], axis=1).max() * abs(np.dot(raw, raw) - 1)
    assert expected > 1e-9
    assert row["quaternion_normalization_displacement_bound_m"] == pytest.approx(expected)
    assert row["capsule_surface_clearance_lower_bound_m"] == pytest.approx(baseline - expected)


def test_capsule_radius_contact_is_not_confused_with_clear_centerline():
    data, report = archive_case()
    data["needle_poses"][0, :3] = [0.003, 0.003, -0.0001]
    certificate = check_archive(data, report)
    scene = certificate["scenes"][0]
    assert scene["minimum_sample_centerline_surface_distance_m"] > 0
    assert abs(scene["tip_full_pad_winding_number"]) < 0.5
    assert not scene["full_shaft_outside_certified"]
    assert not certificate["all_passed"]


def test_unsampled_crossing_cannot_pass_with_coarse_sampling():
    data, report = archive_case()
    data["needle_poses"][0, :3] = [-0.01, 0.002, 0.002]
    data["needle_centerline"][1] = [0.03, 0, 0]
    certificate = check_archive(data, report, spacing=1.0)
    scene = certificate["scenes"][0]
    assert certificate["samples"] == 2
    assert scene["minimum_sample_centerline_surface_distance_m"] > data["needle_radius"]
    assert scene["capsule_surface_clearance_lower_bound_m"] < 0
    assert not certificate["all_passed"]


def test_needle_inside_inactive_pad_is_rejected_even_with_positive_unsigned_clearance():
    data, report = archive_case()
    data["reference_positions"] = np.vstack((data["reference_positions"], data["reference_positions"] + 0.02))
    data["reference_triangles"] = np.vstack((data["reference_triangles"], data["reference_triangles"] + 4))
    data["needle_poses"][0, :3] = [0.021, 0.021, 0.021]
    certificate = check_archive(data, report)
    scene = certificate["scenes"][0]
    assert scene["capsule_surface_clearance_lower_bound_m"] > 0
    assert abs(scene["tip_full_pad_winding_number"]) > 0.5
    assert not certificate["all_passed"]


def test_clearance_uses_deformed_tissue_instead_of_rest_geometry():
    data, report = archive_case()
    data["fixed_particle_indices"] = np.array([], dtype=np.int32)
    data["tissue_positions"][0, :, 2] += 0.02
    data["needle_poses"][0, :3] = [0.001, 0.001, 0.021]
    deformed = check_archive(data, report)
    assert not deformed["all_passed"]
    data["tissue_positions"] = data["tissue_rest_positions"][None].astype(np.float32)
    assert check_archive(data, report)["all_passed"]


def test_positive_clearance_does_not_hide_fixed_boundary_motion_or_inversion():
    data, report = archive_case()
    data["tissue_positions"][0, 0, 2] += 1e-6
    certificate = check_archive(data, report)
    assert certificate["scenes"][0]["full_shaft_outside_certified"]
    assert not certificate["scenes"][0]["fixed_vertices_exact"]
    assert not certificate["all_passed"]
    data, report = archive_case()
    data["tissue_positions"][0, [1, 2]] = data["tissue_positions"][0, [2, 1]]
    certificate = check_archive(data, report)
    assert certificate["scenes"][0]["minimum_tet_volume_ratio"] < 0
    assert not certificate["all_passed"]


@pytest.mark.parametrize("issue", ["failure", "history", "engagement", "speed", "time"])
def test_clear_geometry_cannot_override_failed_or_incomplete_physical_evidence(issue):
    data, report = archive_case()
    if issue == "failure":
        report["final_diagnostics"][0]["failure_reason"] = "coupling did not converge"
    elif issue == "history":
        report["first_failure_step"][0] = 10
    elif issue == "engagement":
        report["final_diagnostics"][0]["engaged_track_length_m"] = 0.001
    elif issue == "speed":
        data["needle_velocities"][0, 0] = 0.1
    else:
        report["final_diagnostics"][0]["physical_time_s"] = 0.5
    assert not check_archive(data, report)["all_passed"]


@pytest.mark.parametrize("issue", ["nan", "open_surface", "quaternion", "mapping", "index", "shape"])
def test_malformed_state_and_geometry_cannot_be_certified(issue):
    data, report = archive_case()
    if issue == "nan":
        data["tissue_positions"][0, 1, 0] = np.nan
    elif issue == "open_surface":
        data["reference_triangles"] = data["reference_triangles"][:-1]
    elif issue == "quaternion":
        data["needle_poses"][0, 3:] = 0
    elif issue == "mapping":
        data["tissue_rest_positions"][0, 0] = 1e-9
    elif issue == "index":
        data["reference_triangles"][0, 0] = -1
    else:
        data["needle_velocities"] = np.zeros((2, 6))
    with pytest.raises(ValueError):
        check_archive(data, report)


def write_official_archive(tmp_path):
    data, report = archive_case()
    snapshots = [
        {
            "env_id": 0,
            "needle_pose": data["needle_poses"][0],
            "needle_velocity": data["needle_velocities"][0],
            "tissue_positions": data["tissue_positions"][0],
            "tissue_velocities": data["tissue_velocities"][0],
            "diagnostics": report["final_diagnostics"][0],
        }
    ]
    path = tmp_path / "reference.final_state.npz"
    report["final_state"] = save_final_state(
        path, data, snapshots, solver_fingerprint=report["solver_fingerprint"], physical_steps=60
    )
    return path, report


def test_official_archive_roundtrip_binds_physical_metadata_and_file_hash(tmp_path):
    path, report = write_official_archive(tmp_path)
    with np.load(path, allow_pickle=False) as data:
        assert all(data[key].dtype.kind != "O" for key in data.files)
        assert "SHA256" in check_provenance(data, report, report["final_state"]["sha256"])
        assert check_archive(data, report)["all_passed"]
        with pytest.raises(ValueError, match="hash"):
            check_provenance(data, report, "wrong-hash")
        altered = copy.deepcopy(report)
        altered["solver_fingerprint"] = "different-physics"
        with pytest.raises(ValueError, match="solver_fingerprint"):
            check_provenance(data, altered, report["final_state"]["sha256"])


def test_legacy_archive_requires_exact_final_pose_trace():
    data, report = archive_case()
    assert "Legacy" in check_provenance(data, report, "legacy")
    report["trace"][-1]["needle_poses"][0][0] += 0.001
    with pytest.raises(ValueError, match="final-step pose trace"):
        check_provenance(data, report, "legacy")


def test_checker_cli_returns_failure_status_and_saves_failed_certificate(tmp_path):
    path, report = write_official_archive(tmp_path)
    report["first_failure_step"][0] = 10
    report_path = tmp_path / "reference.json"
    report_path.write_text(json.dumps(report))
    output = tmp_path / "certificate.json"
    script = Path(__file__).parents[1] / "scripts/check_reference_clearance.py"
    result = subprocess.run(
        [sys.executable, str(script), "--state", str(path), "--report", str(report_path), "--output", str(output)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 1, result.stderr
    assert not json.loads(output.read_text())["all_passed"]
