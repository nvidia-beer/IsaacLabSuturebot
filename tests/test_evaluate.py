"""Evaluation artifacts preserve the actual task and stereo calibration."""

from __future__ import annotations

import argparse
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tensordict import TensorDict

from isaaclab_suturebot.evaluate import ablate_stereo_observations, evaluation_report, main


class EvaluationProvenanceTests(unittest.TestCase):
    def test_trace_output_must_be_npz_and_distinct_from_evaluation_report(self):
        for flags in (
            ["--trace-output", "trace.json"],
            ["--trace-output", "same.npz", "--output", "same.npz"],
        ):
            with self.subTest(flags=flags), patch("sys.argv", ["suturebot-evaluate", "--controller", "zero", *flags]):
                with self.assertRaisesRegex(SystemExit, "separate .npz"):
                    main()

    def setUp(self):
        self.args = argparse.Namespace(
            controller="student",
            stage="insert",
            checkpoint=Path("logs/student/model_final.pt"),
            seed=123,
            num_envs=2,
            gate=Path("outputs/scaling.json"),
            camera_source="recording",
            stereo_ablation="none",
            student_inputs="stereo",
        )
        self.gate = {
            "solver_fingerprint": "physical-source-digest",
            "runtime_identity": {"assets": {"sha256": "physical-asset-digest"}, "hardware": {"gpu_uuid": "gpu"}},
        }
        self.camera = {
            "width": 96,
            "height": 72,
            "baseline_m": 0.0076,
            "provenance": "fitted nonrectified optical pair",
            "world_from_recording": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -0.001], [0, 0, 0, 1]],
        }
        self.parameters = {
            "args": self.args,
            "gate": self.gate,
            "checkpoint_info": {"mode": "student", "stage": "insert", "seed": 42},
            "environment_config": {"stereo": True, "episode_length_s": 12, "class_type": int},
            "runner_config": {"obs_groups": {"student": ["stereo_rgb", "proprioception"]}},
            "camera": self.camera,
            "results": [{"env_id": 0, "success": True}, {"env_id": 1, "success": False}],
            "wall_seconds": 42.0,
        }

    def test_student_artifact_preserves_calibration_and_physics_provenance(self):
        report = evaluation_report(**self.parameters)
        self.assertEqual(report["runtime_identity"], self.gate["runtime_identity"])
        self.assertEqual(report["checkpoint_metadata"], self.parameters["checkpoint_info"])
        self.assertEqual(report["camera"], self.camera)
        self.assertEqual(report["camera_source"], "recording")
        self.assertEqual(report["stereo_ablation"], "none")
        self.assertEqual(report["student_inputs"], "stereo")
        self.assertTrue(report["camera_observations_enabled"])
        self.assertEqual(report["runner_configuration"], self.parameters["runner_config"])
        self.assertEqual(report["checkpoint"], str(self.args.checkpoint.resolve()))
        self.assertEqual(report["scaling_evidence"], str(self.args.gate.resolve()))
        self.assertEqual(report["environment_configuration"]["class_type"], repr(int))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_state_reference_does_not_claim_camera_observations_or_a_checkpoint(self):
        self.args.controller, self.args.checkpoint = "reference", None
        report = evaluation_report(
            **{
                **self.parameters,
                "checkpoint_info": None,
                "environment_config": {"stereo": False},
                "runner_config": None,
                "camera": None,
            }
        )
        self.assertFalse(report["camera_observations_enabled"])
        for field in ("camera", "checkpoint", "checkpoint_metadata", "runner_configuration"):
            self.assertIsNone(report[field])

    def test_incomplete_episode_is_counted_and_cannot_inflate_success_rate(self):
        report = evaluation_report(**{**self.parameters, "results": [{"env_id": 0, "success": True}, None]})
        self.assertEqual(report["episodes_completed"], 1)
        self.assertIsNone(report["success_rate"])
        self.assertEqual(report["observed_successes"], 1)
        self.assertEqual(report["episodes_unknown"], 1)
        self.assertEqual(report["unknown_env_ids"], [1])
        self.assertEqual(report["completed_episode_success_fraction"], 1)
        self.assertFalse(report["evaluation_completed"])
        self.assertIsNone(report["episodes"][1])

    def test_completed_rate_retains_actual_flags_and_denominator(self):
        report = evaluation_report(**self.parameters)
        self.assertEqual(report["success_rate"], 0.5)
        self.assertEqual(report["completed_episode_success_fraction"], 0.5)
        self.assertEqual(report["episodes_unknown"], 0)
        self.assertTrue(report["evaluation_completed"])
        self.assertFalse(report["evaluation_interrupted"])
        self.assertIsNone(report["interruption_reason"])

    def test_nonfinite_metadata_cannot_be_written_as_invalid_json(self):
        with self.assertRaises(ValueError):
            evaluation_report(**{**self.parameters, "camera": {**self.camera, "baseline_m": float("nan")}})


class StereoAblationTests(unittest.TestCase):
    def setUp(self):
        self.pixels = torch.arange(2 * 6 * 4 * 5, dtype=torch.float32).reshape(2, 6, 4, 5)
        self.observations = TensorDict(
            {"stereo_rgb": self.pixels, "proprioception": torch.rand(2, 17), "teacher_state": torch.rand(2, 43)},
            batch_size=[2],
        )
        self.original = self.observations.clone()

    def test_blank_replaces_only_rgb_without_mutating_environment_cache(self):
        modified = ablate_stereo_observations(self.observations, "blank")
        self.assertEqual(torch.count_nonzero(modified["stereo_rgb"]), 0)
        self.assertNotEqual(modified["stereo_rgb"].data_ptr(), self.pixels.data_ptr())
        for group in self.observations.keys():
            torch.testing.assert_close(self.observations[group], self.original[group], rtol=0, atol=0)
        for group in ("proprioception", "teacher_state"):
            torch.testing.assert_close(modified[group], self.original[group], rtol=0, atol=0)

    def test_swap_preserves_rgb_channel_order_and_each_eye_pixels(self):
        modified = ablate_stereo_observations(self.observations, "swap")
        torch.testing.assert_close(modified["stereo_rgb"][:, :3], self.original["stereo_rgb"][:, 3:], rtol=0, atol=0)
        torch.testing.assert_close(modified["stereo_rgb"][:, 3:], self.original["stereo_rgb"][:, :3], rtol=0, atol=0)
        torch.testing.assert_close(self.observations["stereo_rgb"], self.original["stereo_rgb"], rtol=0, atol=0)

    def test_none_preserves_the_original_observation_object(self):
        self.assertIs(ablate_stereo_observations(self.observations, "none"), self.observations)

    def test_each_step_uses_fresh_pixels_without_repeatedly_swapping_cached_observations(self):
        first = ablate_stereo_observations(self.observations, "swap")
        self.observations["stereo_rgb"] = self.pixels + 1000
        second = ablate_stereo_observations(self.observations, "swap")
        torch.testing.assert_close(second["stereo_rgb"], first["stereo_rgb"] + 1000, rtol=0, atol=0)
        torch.testing.assert_close(self.observations["stereo_rgb"], self.pixels + 1000, rtol=0, atol=0)

    def test_two_frame_swap_preserves_temporal_order_and_swaps_each_eye_pair(self):
        pixels = torch.arange(2 * 12 * 4 * 5, dtype=torch.float32).reshape(2, 12, 4, 5)
        self.observations["stereo_rgb"] = pixels
        modified = ablate_stereo_observations(self.observations, "swap")["stereo_rgb"]
        for frame in range(2):
            offset = 6 * frame
            torch.testing.assert_close(
                modified[:, offset : offset + 3], pixels[:, offset + 3 : offset + 6], rtol=0, atol=0
            )
            torch.testing.assert_close(
                modified[:, offset + 3 : offset + 6], pixels[:, offset : offset + 3], rtol=0, atol=0
            )
        torch.testing.assert_close(self.observations["stereo_rgb"], pixels, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(ablate_stereo_observations(self.observations, "blank")["stereo_rgb"]), 0)

    def test_incomplete_stereo_history_channels_are_rejected(self):
        self.observations["stereo_rgb"] = torch.zeros(2, 9, 4, 5)
        with self.assertRaisesRegex(ValueError, "6\\*history"):
            ablate_stereo_observations(self.observations, "swap")

    def test_ablation_is_rejected_for_nonstudent_controllers_before_launch(self):
        for controller in ("teacher", "reference", "zero"):
            with self.subTest(controller=controller):
                with patch(
                    "sys.argv",
                    [
                        "suturebot-evaluate",
                        "--controller",
                        controller,
                        "--checkpoint",
                        "unused.pt",
                        "--stereo-ablation",
                        "blank",
                    ],
                ):
                    with self.assertRaisesRegex(SystemExit, "require --controller student"):
                        main()


if __name__ == "__main__":
    unittest.main()
