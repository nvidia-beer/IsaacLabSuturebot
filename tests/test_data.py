"""Check recording provenance and the geometry conventions that affect stereo training."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from isaaclab_suturebot.data import (
    inspect_dataset_episode,
    load_recording,
    resize_intrinsics,
    validate_point_bindings,
)


def point_report():
    return {
        "points": [
            {
                "label": label,
                "region_id": 1,
                "triangle_index": i,
                "reference_vertex_indices": [0, 1, 2],
                "barycentric": [0.2, 0.3, 0.5],
                "position_world_m": [i * 0.005, 0, 0],
                "pixel_original": [100 + i, 100],
            }
            for i, label in enumerate(("insertion", "exit"))
        ]
    }


class StereoRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "recording.json"
        self.timestamps = np.array([1700000000000000000, 1700000000033333333, 1700000000070000000], dtype=np.int64)
        self.poses = np.tile(np.eye(4), (3, 2, 1, 1))
        self.poses[:, 1, 0, 3] = 0.006
        self.valid = np.array([[False, False], [True, True], [True, True]])
        np.savez(
            self.root / "motion.npz",
            timestamps_ns=self.timestamps,
            time_s=(self.timestamps - self.timestamps[0]) * 1e-9,
            body_valid=np.array([False, True, True]),
        )
        self.save_cameras()
        (self.root / "points.json").write_text(json.dumps(point_report()))
        self.manifest = {
            "schema_version": 1,
            "sample_id": "fixture",
            "source_episode": "tissue_3/2_needle_throw/fixture",
            "motion_npz": "motion.npz",
            "camera_poses_npz": "camera_poses.npz",
            "camera_order": ["left", "right"],
            "cameras": {
                name: {
                    "K": [[1000, 0, 480], [0, 1000, 270], [0, 0, 1]],
                    "D": [0] * 5,
                    "image_size": [960, 540],
                    "overlay_size": [240, 135],
                    "frame_count": 3,
                    "frame_path_pattern": f"images/{name}/{{frame:06d}}.jpg",
                }
                for name in ("left", "right")
            },
            "point_labels": {"report": "points.json"},
        }
        self.save_manifest()

    def tearDown(self):
        self.temp.cleanup()

    def save_manifest(self):
        self.path.write_text(json.dumps(self.manifest))

    def save_cameras(self, **overrides):
        data = dict(
            camera_poses_cv=self.poses,
            camera_valid=self.valid,
            timestamps_ns=self.timestamps,
            camera_order=np.array(["left", "right"]),
        )
        data.update(overrides)
        np.savez(self.root / "camera_poses.npz", **data)

    def test_resize_projects_the_same_pixel_centers(self):
        K = np.array([[1091.9249, 0, 361.3583], [0, 1088.0859, 110.6116], [0, 0, 1]])
        resized = resize_intrinsics(K, (960, 540), (192, 108))
        point = np.array([0.01, -0.002, 0.075])
        native = K @ point
        small = resized @ point
        np.testing.assert_allclose(small[:2] / small[2], (native[:2] / native[2] + 0.5) / 5 - 0.5)
        self.assertAlmostEqual(resized[0, 2], (K[0, 2] + 0.5) / 5 - 0.5)

    def test_stereo_order_and_baseline_are_explicit(self):
        recording = load_recording(self.path)
        self.assertEqual(recording.camera_names, ("left", "right"))
        self.assertEqual([p.label for p in recording.points], ["insertion", "exit"])
        self.assertAlmostEqual(recording.report()["fitted_baseline_m"], 0.006)
        self.assertEqual(recording.report()["common_supported_frames"], [1, 2])
        with self.assertRaises(ValueError):
            recording.camera_transform("psm1", 1)
        with self.assertRaises(ValueError):
            recording.camera_transform("left", 0)

    def test_swapped_order_is_rejected(self):
        self.manifest["camera_order"] = ["right", "left"]
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "left, right"):
            load_recording(self.path)

    def test_misaligned_camera_timestamps_are_rejected(self):
        self.save_cameras(timestamps_ns=self.timestamps + 1)
        with self.assertRaisesRegex(ValueError, "timestamps differ"):
            load_recording(self.path)

    def test_scaled_or_reflected_camera_is_not_a_pose(self):
        for scale in (2, -1):
            with self.subTest(scale=scale):
                self.poses[1, 0, 0, 0] = scale
                self.save_cameras()
                with self.assertRaisesRegex(ValueError, "proper rigid"):
                    load_recording(self.path)

    def test_placeholder_cannot_be_real_stereo(self):
        self.manifest["cameras"]["left"]["placeholder"] = True
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "measured source"):
            load_recording(self.path)

    def test_report_does_not_claim_rendered_images_or_metric_calibration(self):
        report = load_recording(self.path).report((192, 108))
        flags = report["provenance"]
        self.assertFalse(flags["physical_simulation"])
        self.assertFalse(flags["absolute_metric_accuracy_validated"])
        self.assertFalse(flags["prepared_jpegs_are_rendered_policy_observations"])
        self.assertFalse(flags["point_labels_are_contact_events"])
        self.assertEqual(report["cameras"]["left"]["image_size"], [192, 108])
        json.dumps(report, allow_nan=False)

    def test_binding_tracks_deformed_material_vertices(self):
        insertion, _ = validate_point_bindings(point_report())
        vertices = np.array([[0, 0, 1], [1, 0, 2], [0, 1, 3]])
        np.testing.assert_allclose(insertion.position_from_vertices(vertices), [0.3, 0.5, 2.3])
        with self.assertRaises(ValueError):
            insertion.position_from_vertices(vertices[:2])

    def test_nonconvex_or_nonfinite_binding_is_rejected(self):
        for bad in ([0.2, 0.3, 0.7], [-0.1, 0.5, 0.6], [float("nan"), 0, 1]):
            report = point_report()
            report["points"][0]["barycentric"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_point_bindings(report)

    def test_multiple_pairs_are_rejected(self):
        report = point_report()
        report["points"].append(copy.deepcopy(report["points"][0]))
        with self.assertRaisesRegex(ValueError, "Exactly one"):
            validate_point_bindings(report)

    def test_absolute_and_escaping_asset_paths_are_rejected(self):
        for name in ("/etc/passwd", "../outside.npz"):
            self.manifest["motion_npz"] = name
            self.save_manifest()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "inside"):
                load_recording(self.path)

    def test_external_csv_and_stereo_inspection(self):
        columns = ["timestamp"]
        columns += [f"{arm}_pose.position.{a}" for arm in ("psm1", "psm2") for a in "xyz"]
        columns += [f"{arm}_pose.orientation.{a}" for arm in ("psm1", "psm2") for a in "xyzw"]
        with (self.root / "ee_csv.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for ts in self.timestamps:
                writer.writerow([str(ts)] + [0] * (len(columns) - 1))
        (self.root / "clicked_point.csv").write_text("x,y\n100,120\n110,140\n")
        for name in ("left", "right"):
            (self.root / f"{name}.mp4").write_bytes(b"test video placeholder; ffprobe deliberately mocked")
        with patch("isaaclab_suturebot.data.shutil.which", return_value=None):
            report = inspect_dataset_episode(self.root, hash_videos=True)
        self.assertEqual(report["frame_count"], 3)
        self.assertEqual(report["timestamps_ns"], [int(self.timestamps[0]), int(self.timestamps[-1])])
        self.assertEqual(list(report["videos"]), ["left", "right"])
        self.assertEqual(len(report["videos"]["left"]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
