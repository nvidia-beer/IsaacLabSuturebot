"""Scaling evidence must prove the exact physical workload before tasks run."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from newton_solver_suturebot.parallel import SutureSceneConfig

from isaaclab_suturebot.scaling import (
    GATE_SCHEMA_VERSION,
    REQUIRED_CHECKS,
    asset_fingerprint,
    minimum_volume_ratio,
    physical_configuration,
    validate_gate,
)


def fixture_runtime(config):
    return {
        "physical_configuration": physical_configuration(config),
        "assets": {"sha256": "fixture-assets", "files": {"phantom/mesh.usda": "fixture-mesh"}},
        "dependencies": {"newton": "fixture-version"},
        "hardware": {"gpu_uuid": "fixture-device", "device_name": "fixture-gpu"},
    }


class ScalingGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "gate.json"
        self.config = SutureSceneConfig(device="cpu")
        self.report = {
            "schema_version": GATE_SCHEMA_VERSION,
            "passed": True,
            "num_envs": 8,
            "checks": dict.fromkeys(REQUIRED_CHECKS, True),
            "solver_fingerprint": "current-solver",
            "device": "cpu",
            "config": asdict(self.config),
            "runtime_identity": fixture_runtime(self.config),
            "minimum_volume_ratios": [1.0] * 8,
            "measured_steps": 120,
            "warmup_steps": 8,
            "vertices_per_scene": 7205,
            "tetrahedra_per_scene": 27364,
            "measured_seconds": 10.0,
            "environment_steps_per_second": 96.0,
            "overlap_fraction": 1.0,
        }
        self.source_patch = patch("isaaclab_suturebot.scaling.solver_fingerprint", return_value="current-solver")
        self.runtime_patch = patch("isaaclab_suturebot.scaling.runtime_identity", side_effect=fixture_runtime)
        self.source_patch.start()
        self.runtime_patch.start()

    def tearDown(self):
        self.runtime_patch.stop()
        self.source_patch.stop()
        self.temp.cleanup()

    def validate(self, **kwargs):
        self.path.write_text(json.dumps(self.report))
        return validate_gate(self.path, **kwargs)

    def test_valid_eight_world_gate_allows_smaller_inference(self):
        for count in (1, 2, 8):
            with self.subTest(count=count):
                self.assertTrue(self.validate(num_envs=count, config=self.config, device="cpu")["passed"])

    def test_failed_or_legacy_gate_cannot_enable_training(self):
        for field, value in (("passed", False), ("passed", "true"), ("schema_version", 1), ("schema_version", True)):
            with self.subTest(field=field, value=value):
                original = self.report[field]
                self.report[field] = value
                with self.assertRaises(ValueError):
                    self.validate()
                self.report[field] = original

    def test_every_required_boolean_check_is_required(self):
        for missing in REQUIRED_CHECKS:
            with self.subTest(missing=missing):
                self.report["checks"].pop(missing)
                with self.assertRaises(ValueError):
                    self.validate()
                self.report["checks"][missing] = True

    def test_empty_missing_or_truthy_nonboolean_checks_do_not_pass(self):
        original = self.report["checks"]
        for checks in ({}, None, dict.fromkeys(REQUIRED_CHECKS, "true"), dict.fromkeys(REQUIRED_CHECKS, 1)):
            with self.subTest(checks=checks):
                self.report["checks"] = checks
                with self.assertRaises(ValueError):
                    self.validate()
        self.report.pop("checks")
        with self.assertRaises(ValueError):
            self.validate()
        self.report["checks"] = original

    def test_failed_extra_check_does_not_disappear(self):
        self.report["checks"]["additional_audit"] = False
        with self.assertRaises(ValueError):
            self.validate()

    def test_gate_requires_eight_worlds_and_bounded_integer_request(self):
        for count in (0, 7, 8.0, True):
            with self.subTest(evidence_count=count):
                self.report["num_envs"] = count
                with self.assertRaises(ValueError):
                    self.validate()
        self.report["num_envs"] = 8
        for count in (0, -1, 9, 1.5, True):
            with self.subTest(requested_count=count), self.assertRaises(ValueError):
                self.validate(num_envs=count)

    def test_stale_solver_code_is_rejected(self):
        self.report["solver_fingerprint"] = "old-source"
        with self.assertRaisesRegex(ValueError, "Solver sources changed"):
            self.validate()

    def test_stale_hardware_assets_or_dependencies_are_rejected(self):
        for group in ("hardware", "assets", "dependencies"):
            original = copy.deepcopy(self.report["runtime_identity"][group])
            self.report["runtime_identity"][group] = {"old": "identity"}
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "changed"):
                self.validate()
            self.report["runtime_identity"][group] = original

    def test_reset_seed_and_free_air_noise_may_change(self):
        config = asdict(self.config)
        config.update(seed=123, reset_position_noise_m=0.0007)
        self.assertTrue(self.validate(config=config)["passed"])

    def test_target_resolution_timestep_and_solver_budget_must_match(self):
        for field, value in (
            ("substeps", 2),
            ("frame_dt", 1 / 30),
            ("region", 2),
            ("entry_xy", [0.02, -0.04]),
            ("exit_xy", [0.04, -0.048]),
            ("translation_step", 0.001),
            ("rotation_step", 0.1),
            ("needle_solver", "mujoco-fem"),
            ("example_arguments", ["--solver-iterations", "10"]),
        ):
            config = asdict(self.config)
            config[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed"):
                self.validate(config=config)

    def test_different_or_inconsistent_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"):
            self.validate(device="cuda:0")
        self.report["device"] = "cuda:0"
        with self.assertRaisesRegex(ValueError, "device"):
            self.validate()

    def test_incomplete_config_or_missing_runtime_evidence_is_rejected(self):
        self.report["config"].pop("substeps")
        with self.assertRaises(ValueError):
            self.validate()
        self.report["config"] = asdict(self.config)
        self.report.pop("runtime_identity")
        with self.assertRaises(ValueError):
            self.validate()

    def test_reported_config_cannot_disagree_with_bound_config(self):
        self.report["config"]["substeps"] = 2
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.validate()

    def test_each_world_requires_finite_positive_volume_evidence(self):
        for ratios in ([], [1] * 7, [1] * 7 + [0], [1] * 7 + [-1], [1] * 7 + [float("nan")]):
            with self.subTest(ratios=ratios):
                self.report["minimum_volume_ratios"] = ratios
                with self.assertRaisesRegex(ValueError, "volume"):
                    self.validate()

    def test_positive_measurements_and_workload_counts_are_required(self):
        for field, value in (
            ("measured_steps", 1),
            ("warmup_steps", 0),
            ("vertices_per_scene", 0),
            ("tetrahedra_per_scene", 0),
            ("measured_seconds", 0),
            ("environment_steps_per_second", float("inf")),
            ("overlap_fraction", 0),
            ("overlap_fraction", 1.1),
        ):
            original = self.report[field]
            self.report[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate()
            self.report[field] = original

    def test_volume_ratio_detects_inversion_and_preserves_scale(self):
        rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        tets = np.array([[0, 1, 2, 3]])
        self.assertAlmostEqual(minimum_volume_ratio(rest * 2, rest, tets), 8)
        inverted = rest.copy()
        inverted[[1, 2]] = inverted[[2, 1]]
        self.assertLess(minimum_volume_ratio(inverted, rest, tets), 0)

    def test_usd_payload_and_region_map_changes_invalidate_asset_fingerprint(self):
        root = Path(self.temp.name) / "package"
        phantom = root / "examples/assets/phantom_pad"
        needle = root / "examples/assets/needle_insertion"
        phantom.mkdir(parents=True)
        needle.mkdir(parents=True)
        (phantom / "phantom_regions.usd").write_text("#usda 1.0\n( subLayers = [@payload.usda@] )\n")
        payload = phantom / "payload.usda"
        payload.write_text('#usda 1.0\ndef Xform "Pad" {}\n')
        mapping = phantom / "suturebot_region_map.json"
        mapping.write_text('{"regions": []}\n')
        (needle / "needle.usda").write_text('#usda 1.0\ndef Xform "Needle" {}\n')
        with patch("isaaclab_suturebot.scaling._solver_root", return_value=root):
            before = asset_fingerprint(self.config)
            payload.write_text('#usda 1.0\ndef Xform "ChangedPad" {}\n')
            changed_payload = asset_fingerprint(self.config)
            mapping.write_text('{"regions": [{"id": 1}]}\n')
            changed_mapping = asset_fingerprint(self.config)
        self.assertNotEqual(before["sha256"], changed_payload["sha256"])
        self.assertNotEqual(changed_payload["sha256"], changed_mapping["sha256"])
        self.assertIn("phantom/payload.usda", before["files"])


if __name__ == "__main__":
    unittest.main()
