"""The available rig must respond through actual finite joint actuation on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
def test_bundled_psm_joint_actuation_cpu(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "psm.json"
    result = subprocess.run(
        [sys.executable, str(root / "scripts/check_psm_actuation.py"), "--output", str(output)],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["all_passed"]
    assert report["device"] == "cpu"
    assert not report["integrated_suturing"]
    assert not report["needle_attached"]
    assert report["model"]["body_count"] == 18
    assert report["model"]["native_nv"] == 22
    assert len(report["model"]["instrument_joints"]) == 16
    assert report["provenance"]["files_sha256"]["suturebot_rig.usda"]
    for command in report["commands"]:
        assert command["initial_rad"] != command["first_step_rad"] != command["target_rad"]
        assert command["final_error_rad"] < command["initial_error_rad"] * 0.02
