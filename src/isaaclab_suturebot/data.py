"""Portable, read-only SutureBot stereo recording and material-label inspection.

Recorded pixels and robot poses are demonstration data, not simulated observations.
The prepared optical calibration and 3-D label locations are fitted estimates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STEREO_CAMERAS = ("left", "right")
DEFAULT_SAMPLE = "tissue3_215300"


def default_recording_path(sample: str = DEFAULT_SAMPLE) -> Path:
    """Locate installed/submodule assets without importing the physical solver."""
    if not sample or Path(sample).name != sample or sample in (".", ".."):
        raise ValueError("sample must be a single bundled recording name")
    spec = importlib.util.find_spec("newton_solver_suturebot")
    if spec is None or spec.origin is None:
        raise FileNotFoundError("Install the newton-solver-suturebot submodule before loading bundled data")
    path = Path(spec.origin).parent / "examples/assets/dvrk/recordings" / sample / "recording.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing bundled recording: {path}")
    return path.resolve()


def _size(value: Any, name: str) -> tuple[int, int]:
    if len(value) != 2 or any(isinstance(x, bool) or int(x) != x or x <= 0 for x in value):
        raise ValueError(f"{name} must contain positive integer width, height")
    return int(value[0]), int(value[1])


def resize_intrinsics(K: Any, native_size: Any, target_size: Any) -> np.ndarray:
    """Resize a CV intrinsic matrix using pixel centers, including off-center principal points.

    ``u_native = (u_resized + .5) * native_width / resized_width - .5``.
    Sizes are (width, height); distortion coefficients are unchanged.
    """
    matrix = np.asarray(K, dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[2], (0, 0, 1), atol=1e-12, rtol=0)
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
    ):
        raise ValueError("K must be a finite pinhole intrinsic matrix with positive focal lengths")
    width, height = _size(native_size, "native_size")
    new_width, new_height = _size(target_size, "target_size")
    sx, sy = new_width / width, new_height / height
    pixel_resize = np.array(((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)))
    return pixel_resize @ matrix


@dataclass(frozen=True)
class MaterialPoint:
    """A point on a region's reference triangle; labels do not encode contact times."""

    label: str
    region_id: int
    triangle_index: int
    reference_vertex_indices: tuple[int, int, int]
    barycentric: tuple[float, float, float]
    position_world_m: tuple[float, float, float]
    pixel_original: tuple[float, float]

    def position_from_vertices(self, vertices_world: Any) -> np.ndarray:
        """Transport the point on its region's deformed world-space vertices."""
        vertices = np.asarray(vertices_world)
        indices = np.asarray(self.reference_vertex_indices)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or max(indices) >= len(vertices):
            raise ValueError("Expected this region's complete indexed world-space vertex array")
        selected = vertices[indices]
        if not np.isfinite(selected).all():
            raise ValueError("Point-binding vertices must be finite")
        return np.asarray(self.barycentric) @ selected


def validate_point_bindings(report: dict[str, Any]) -> tuple[MaterialPoint, MaterialPoint]:
    """Validate exactly one insertion/exit pair; this is not a metric-calibration check."""
    points = report.get("points", [])
    if len(points) != 2 or {point.get("label") for point in points} != {"insertion", "exit"}:
        raise ValueError("Exactly one insertion point and one exit point are required")
    result = []
    for label in ("insertion", "exit"):
        point = next(point for point in points if point["label"] == label)
        region, triangle = point["region_id"], point["triangle_index"]
        if type(region) is not int or region < 1 or type(triangle) is not int or triangle < 0:
            raise ValueError("Region IDs and triangle indices must be valid integers")
        indices = point["reference_vertex_indices"]
        if len(indices) != 3 or len(set(indices)) != 3 or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError("Each binding needs three distinct nonnegative reference vertex indices")
        bary = np.asarray(point["barycentric"], dtype=float)
        position = np.asarray(point["position_world_m"], dtype=float)
        pixel = np.asarray(point["pixel_original"], dtype=float)
        if (
            bary.shape != (3,)
            or not np.isfinite(bary).all()
            or np.any(bary < -1e-6)
            or np.any(bary > 1 + 1e-6)
            or not np.isclose(bary.sum(), 1, atol=1e-6, rtol=0)
            or position.shape != (3,)
            or not np.isfinite(position).all()
            or pixel.shape != (2,)
            or not np.isfinite(pixel).all()
        ):
            raise ValueError("Invalid barycentric binding, position or source pixel")
        result.append(
            MaterialPoint(label, region, triangle, tuple(indices), tuple(bary), tuple(position), tuple(pixel))
        )
    if np.linalg.norm(np.subtract(result[0].position_world_m, result[1].position_world_m)) < 1e-9:
        raise ValueError("Insertion and exit points must be distinct")
    return tuple(result)


@dataclass
class StereoRecording:
    path: Path
    manifest: dict[str, Any]
    timestamps_ns: np.ndarray
    time_s: np.ndarray
    camera_poses_cv: np.ndarray
    camera_valid: np.ndarray
    point_report: dict[str, Any]
    points: tuple[MaterialPoint, MaterialPoint]
    asset_root: Path
    camera_names: tuple[str, str] = STEREO_CAMERAS

    def asset(self, relative: str) -> Path:
        path = (self.path.parent / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(self.asset_root) or not path.is_file():
            raise ValueError(f"Asset must exist inside the bundled assets tree: {relative}")
        return path

    def camera_intrinsics(self, name: str, size: Any = None) -> np.ndarray:
        if name not in self.camera_names:
            raise ValueError("Policy cameras must be named left or right")
        camera = self.manifest["cameras"][name]
        return resize_intrinsics(camera["K"], camera["image_size"], size or camera["image_size"])

    def camera_transform(self, name: str, frame: int) -> np.ndarray:
        if name not in self.camera_names:
            raise ValueError("Policy cameras must be named left or right")
        if type(frame) is not int or not 0 <= frame < len(self.time_s):
            raise ValueError("Frame must be an original source-frame index")
        index = self.camera_names.index(name)
        if not self.camera_valid[frame, index]:
            raise ValueError("Camera frame is outside prepared measured-data support")
        return self.camera_poses_cv[frame, index].copy()

    def recorded_frame_path(self, name: str, frame: int) -> Path:
        """Return a prepared real-video JPEG, never a generated policy observation."""
        self.camera_transform(name, frame)
        pattern = self.manifest["cameras"][name]["frame_path_pattern"]
        return self.asset(pattern.format(frame=frame))

    def report(self, image_size: Any = None) -> dict[str, Any]:
        valid_frames = np.flatnonzero(self.camera_valid.all(axis=1))
        first = int(valid_frames[0])
        cameras = {}
        for name in self.camera_names:
            source = self.manifest["cameras"][name]
            cameras[name] = {
                "native_size": source["image_size"],
                "image_size": list(image_size or source["image_size"]),
                "K": self.camera_intrinsics(name, image_size).tolist(),
                "D": source.get("D", []),
                "lens_model": source.get("lens_model"),
                "calibration_status": source.get("status", "unspecified"),
                "source_video": source.get("source_video"),
                "prepared_real_jpeg_pattern": source["frame_path_pattern"],
                "prepared_real_jpeg_size": source["overlay_size"],
                "placeholder": source.get("placeholder", False),
                "T_world_from_camera_cv_at_first_supported_frame": self.camera_transform(name, first).tolist(),
            }
        baseline = np.linalg.norm(self.camera_poses_cv[first, 0, :3, 3] - self.camera_poses_cv[first, 1, :3, 3])
        return {
            "schema_version": 1,
            "sample_id": self.manifest["sample_id"],
            "source_episode": self.manifest["source_episode"],
            "camera_order": list(self.camera_names),
            "frame_count": len(self.time_s),
            "common_supported_frames": [first, int(valid_frames[-1])],
            "common_supported_frame_count": len(valid_frames),
            "source_timestamp_duration_s": float(self.time_s[-1] - self.time_s[0]),
            "camera_convention": "+X right, +Y down, +Z forward; T_world_from_camera_cv; metres, Z-up world",
            "fitted_baseline_m": float(baseline),
            "T_left_from_right_at_first_supported_frame": (
                np.linalg.inv(self.camera_poses_cv[first, 0]) @ self.camera_poses_cv[first, 1]
            ).tolist(),
            "rectification": "No rectification is applied; preserve each eye's full intrinsics and optical pose",
            "cameras": cameras,
            "points": self.point_report,
            "provenance": {
                "measured_motion_mode": self.manifest.get("motion", {}).get("mode", "unspecified"),
                "physical_simulation": False,
                "raw_videos_required_at_runtime": False,
                "prepared_jpegs_are_real_source_pixels": not any(c["placeholder"] for c in cameras.values()),
                "prepared_jpegs_are_rendered_policy_observations": False,
                "simulated_observation_requirement": "Render current simulated geometry through left/right cameras for every policy observation",
                "absolute_metric_accuracy_validated": self.manifest.get("alignment", {}).get(
                    "absolute_metric_accuracy_validated", False
                ),
                "alignment_accepted": self.manifest.get("alignment", {}).get("accepted", False),
                "point_bindings_validation": "structural only; conditioned on fitted camera/phantom alignment",
                "point_labels_are_contact_events": False,
                "source_dataset_license": "CC-BY-4.0 per bundled dataset provenance",
            },
        }


def load_recording(path: str | Path | None = None) -> StereoRecording:
    """Load the ordered stereo pair and one material entry/exit pair from a bundle."""
    path = default_recording_path() if path is None else Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported recording schema")
    order = manifest["camera_order"]
    if tuple(order[:2]) != STEREO_CAMERAS or len(set(order)) != len(order):
        raise ValueError("Recording camera order must begin with exactly left, right")
    if set(order) != set(manifest["cameras"]):
        raise ValueError("Camera order must identify every camera exactly once")
    root_name = manifest.get("asset_root", ".")
    asset_root = (path.parent / root_name).resolve()
    if Path(root_name).is_absolute() or not path.parent.is_relative_to(asset_root):
        raise ValueError("asset_root must be a relative ancestor of the recording")
    record = StereoRecording(path, manifest, np.empty(0), np.empty(0), np.empty(0), np.empty(0), {}, (), asset_root)
    with np.load(record.asset(manifest["motion_npz"]), allow_pickle=False) as motion:
        record.timestamps_ns = motion["timestamps_ns"].copy()
        record.time_s = motion["time_s"].copy()
        body_valid = motion["body_valid"].copy()
    with np.load(record.asset(manifest["camera_poses_npz"]), allow_pickle=False) as camera:
        if tuple(camera["camera_order"].tolist()) != tuple(order):
            raise ValueError("Camera trajectory order differs from manifest")
        if not np.array_equal(camera["timestamps_ns"], record.timestamps_ns):
            raise ValueError("Camera and robot timestamps differ")
        record.camera_poses_cv = camera["camera_poses_cv"][:, :2].copy()
        record.camera_valid = camera["camera_valid"][:, :2].copy()
    count = len(record.timestamps_ns)
    if (
        count < 2
        or record.timestamps_ns.shape != (count,)
        or record.timestamps_ns.dtype != np.dtype("int64")
        or np.any(np.diff(record.timestamps_ns) <= 0)
        or record.time_s.shape != (count,)
        or not np.isfinite(record.time_s).all()
        or not np.allclose(
            record.time_s - record.time_s[0], (record.timestamps_ns - record.timestamps_ns[0]) * 1e-9, atol=1e-9, rtol=0
        )
        or body_valid.shape != (count,)
        or body_valid.dtype != bool
        or record.camera_poses_cv.shape != (count, 2, 4, 4)
        or record.camera_valid.shape != (count, 2)
        or record.camera_valid.dtype != bool
    ):
        raise ValueError("Invalid recording timestamps, validity or camera array dimensions")
    record.camera_valid &= body_valid[:, None]
    valid = record.camera_poses_cv[record.camera_valid]
    if (
        not record.camera_valid.all(axis=1).any()
        or not np.isfinite(valid).all()
        or not np.allclose(valid[:, 3, :], (0, 0, 0, 1), atol=1e-7, rtol=0)
        or not np.allclose(np.swapaxes(valid[:, :3, :3], 1, 2) @ valid[:, :3, :3], np.eye(3), atol=1e-5, rtol=0)
        or not np.allclose(np.linalg.det(valid[:, :3, :3]), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("Supported camera poses must be finite proper rigid transforms")
    labels = manifest.get("point_labels", {})
    if labels.get("binding_valid") is False:
        raise ValueError("Recording point bindings are explicitly marked invalid")
    if "report" not in labels:
        raise ValueError("Recording needs one insertion/exit point-label report")
    record.point_report = json.loads(record.asset(labels["report"]).read_text())
    record.points = validate_point_bindings(record.point_report)
    for name in STEREO_CAMERAS:
        camera = manifest["cameras"][name]
        record.camera_intrinsics(name)
        _size(camera["overlay_size"], "overlay_size")
        if camera["frame_count"] != count or camera.get("placeholder", False):
            raise ValueError("Stereo recording requires measured source images with matching frame counts")
        distortion = np.asarray(camera.get("D", []))
        if distortion.ndim != 1 or not np.isfinite(distortion).all():
            raise ValueError("Camera distortion must be a finite vector")
    return record


def inspect_dataset_episode(path: str | Path, *, hash_videos: bool = False) -> dict[str, Any]:
    """Inspect optional original data without importing its preparation environment."""
    path = Path(path).resolve()
    with (path / "ee_csv.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        required = {"timestamp"} | {f"{arm}_pose.position.{axis}" for arm in ("psm1", "psm2") for axis in "xyz"}
        required |= {f"{arm}_pose.orientation.{axis}" for arm in ("psm1", "psm2") for axis in "xyzw"}
        if not required.issubset(columns):
            raise ValueError(f"Missing kinematic columns: {sorted(required - set(columns))}")
        stamps = np.array([int(row["timestamp"]) for row in reader], dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError("Dataset timestamps must be strictly increasing int64 nanoseconds")
    with (path / "clicked_point.csv").open(newline="") as stream:
        clicks = [[float(row["x"]), float(row["y"])] for row in csv.DictReader(stream)]
    if np.asarray(clicks).shape != (2, 2) or not np.isfinite(clicks).all():
        raise ValueError("Selected dataset episode must contain exactly two finite clicked points")
    videos = {}
    for name in STEREO_CAMERAS:
        video = path / f"{name}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        info = {"file": video.name, "bytes": video.stat().st_size, "kind": "real recorded source video"}
        if hash_videos:
            with video.open("rb") as stream:
                info["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if shutil.which("ffprobe"):
            output = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,r_frame_rate,nb_frames",
                    "-of",
                    "json",
                    str(video),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            info["stream"] = json.loads(output.stdout)["streams"][0]
            frames = info["stream"].get("nb_frames", "N/A")
            if frames != "N/A" and int(frames) != len(stamps):
                raise ValueError(f"{name} video frame count does not match source CSV rows")
        videos[name] = info
    return {
        "episode_directory": str(path),
        "frame_count": len(stamps),
        "timestamps_ns": [int(stamps[0]), int(stamps[-1])],
        "duration_s": float(stamps[-1] - stamps[0]) * 1e-9,
        "column_count": len(columns),
        "camera_order": list(STEREO_CAMERAS),
        "videos": videos,
        "clicked_points_left_pixels": {"insertion": clicks[0], "exit": clicks[1]},
        "annotation_semantics": "final-frame insertion/exit pixels, not measured contact timing or 3-D coordinates",
        "read_only": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, help="Prepared recording.json; defaults to portable bundled sample")
    parser.add_argument("--dataset-episode", type=Path, help="Optional original episode with left/right.mp4 and CSVs")
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument(
        "--hash-videos", action="store_true", help="Include SHA-256 hashes of optional raw stereo videos"
    )
    parser.add_argument("--output", type=Path, help="Write JSON report; otherwise print it")
    args = parser.parse_args()
    report = load_recording(args.recording).report(args.image_size)
    if args.dataset_episode:
        report["external_dataset"] = inspect_dataset_episode(args.dataset_episode, hash_videos=args.hash_videos)
        if args.hash_videos:
            report["external_dataset"]["matches_bundled_source_video_sha256"] = {
                name: report["external_dataset"]["videos"][name]["sha256"]
                == (report["cameras"][name].get("source_video") or {}).get("sha256")
                for name in STEREO_CAMERAS
            }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
        print(args.output)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
