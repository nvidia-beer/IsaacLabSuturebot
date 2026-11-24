"""Stereo ray tracing of live Newton tissue and needle state.

The render model is separate from the worker physics models. Each physics world
has an isolated Newton render world; tissue vertices and needle body poses are
copied from the current simulation observations before both eyes are rendered.
No video frame, simulator state overlay, or duplicated monocular image is used
as a policy observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorCamera


def populate_render_worlds(builder: newton.ModelBuilder, geometry: dict[str, Any], num_envs: int) -> None:
    """Add an isolated render mirror of each solver world to a Newton builder."""
    rest = np.asarray(geometry["tissue_rest_positions"], dtype=np.float32)
    triangles = np.asarray(geometry["tissue_triangles"], dtype=np.int32)
    centerline = np.asarray(geometry["needle_centerline"], dtype=np.float32)
    radius = float(geometry["needle_radius"])
    for env_id in range(num_envs):
        builder.begin_world()
        offset = builder.particle_count
        builder.add_particles(rest, np.zeros_like(rest), np.zeros(len(rest)))
        faces = triangles + offset
        builder.add_triangles(*faces.T, color=(0.73, 0.39, 0.43))
        body = builder.add_body(is_kinematic=True, label=f"needle_{env_id}")
        for start, end in zip(centerline[:-1], centerline[1:], strict=True):
            delta = end - start
            length = float(np.linalg.norm(delta))
            if length <= 1e-9:
                continue
            rotation = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(delta / length))
            builder.add_shape_capsule(
                body,
                xform=wp.transform(wp.vec3((start + end) / 2), rotation),
                radius=radius,
                half_height=length / 2,
                cfg=newton.ModelBuilder.ShapeConfig(
                    density=0.0, has_shape_collision=False, has_particle_collision=False
                ),
                color=(0.18, 0.22, 0.28),
            )
        builder.end_world()


@dataclass(frozen=True)
class StereoCamera:
    """Camera-to-world poses [m, quaternion xyzw] and pixel intrinsics.

    ``poses`` is ``[2, 7]`` in left, right order. Rotations use OpenGL optical
    axes (+X right, +Y up, -Z forward). ``intrinsics`` is ``[2, 3, 3]`` at the
    declared resolution. Calibrated OpenCV poses must first flip Y and Z.
    """

    poses: np.ndarray
    intrinsics: np.ndarray
    width: int
    height: int
    provenance: str
    distortion: np.ndarray | None = None
    world_from_recording: np.ndarray | None = None

    def __post_init__(self) -> None:
        poses = np.asarray(self.poses, dtype=np.float32)
        intrinsics = np.asarray(self.intrinsics, dtype=np.float32)
        if poses.shape != (2, 7) or intrinsics.shape != (2, 3, 3):
            raise ValueError("Stereo camera requires poses [2,7] and intrinsics [2,3,3].")
        if self.width < 8 or self.height < 8:
            raise ValueError("Camera images must be at least 8 x 8 pixels.")
        if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
            raise ValueError("Camera calibration contains nonfinite values.")
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=1e-4):
            raise ValueError("Camera quaternions must have unit norm.")
        if np.linalg.norm(poses[1, :3] - poses[0, :3]) < 1e-6:
            raise ValueError("Stereo requires a nonzero left/right baseline.")
        if np.any(intrinsics[:, (0, 1), (0, 1)] <= 0) or not self.provenance:
            raise ValueError("Camera focal lengths and provenance must be provided.")
        object.__setattr__(self, "poses", poses.copy())
        object.__setattr__(self, "intrinsics", intrinsics.copy())
        distortion = np.zeros((2, 12), dtype=np.float32)
        if self.distortion is not None:
            supplied = np.asarray(self.distortion, dtype=np.float32)
            if supplied.ndim != 2 or supplied.shape[0] != 2 or supplied.shape[1] not in (0, 4, 5, 8, 12):
                raise ValueError("OpenCV distortion must have 0, 4, 5, 8 or 12 coefficients per eye.")
            if not np.isfinite(supplied).all():
                raise ValueError("Camera distortion must be finite.")
            distortion[:, : supplied.shape[1]] = supplied
        object.__setattr__(self, "distortion", distortion)

    @classmethod
    def auto_view(
        cls,
        positions: np.ndarray,
        *,
        width: int = 96,
        height: int = 72,
        baseline: float = 0.006,
        distance_scale: float = 1.0,
    ) -> StereoCamera:
        """Frame a Z-up wound with parallel optical axes and a baseline [m].

        This is an explicit synthetic training camera, not a claim of measured
        dVRK calibration. Both cameras share orientation for rectified stereo.
        """
        points = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        if len(points) == 0 or not np.isfinite(points).all() or not np.isfinite(baseline) or baseline <= 0:
            raise ValueError("Auto camera requires finite scene geometry and a positive baseline.")
        if not np.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError("Camera distance_scale must be finite and positive.")
        low, high = points.min(0), points.max(0)
        target = (low + high) * 0.5
        # A modest oblique view shows penetration depth while preserving rectification.
        direction = np.array([0.65, -0.40, 1.0], dtype=np.float32)
        direction /= np.linalg.norm(direction)
        right = np.cross(np.array([0.0, 1.0, 0.0]), direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        rotation = np.column_stack((right, up, direction))
        quat = np.asarray(wp.quat_from_matrix(wp.mat33(rotation)), dtype=np.float32)
        fov = math.radians(48.0)
        extent = max(float(np.ptp(points @ right)) * height / width, float(np.ptp(points @ up)), 0.025)
        distance = 1.15 * extent / (2 * math.tan(fov / 2)) + float(high[2] - low[2])
        center = target + direction * max(distance, 0.045) * distance_scale
        poses = np.stack([np.r_[center + sign * baseline * right / 2, quat] for sign in (-1, 1)])
        focal = height / (2 * math.tan(fov / 2))
        k = np.array([[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]])
        return cls(
            poses,
            np.stack([k, k]),
            width,
            height,
            f"synthetic rectified auto view; distance_scale={distance_scale:g}; not recorded calibration",
        )

    @classmethod
    def from_recording(
        cls,
        recording: Any,
        *,
        frame: int = 4,
        width: int = 96,
        height: int = 72,
        world_from_recording: np.ndarray | None = None,
    ) -> StereoCamera:
        """Import the native fitted optical pair, retaining nonrectified poses.

        ``recording`` is ``data.StereoRecording``. The optional rigid transform
        maps the recorded phantom coordinates into simulation world coordinates.
        The bundled optical calibration is fitted, not independently measured.
        """
        alignment = np.eye(4) if world_from_recording is None else np.asarray(world_from_recording, dtype=float)
        if (
            alignment.shape != (4, 4)
            or not np.isfinite(alignment).all()
            or not np.allclose(alignment[3], [0, 0, 0, 1])
            or not np.allclose(alignment[:3, :3].T @ alignment[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(alignment[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError("world_from_recording must be a finite proper rigid transform.")
        poses, intrinsics, distortion = [], [], []
        cv_from_gl = np.diag([1.0, -1.0, -1.0, 1.0])
        for name in ("left", "right"):
            source = recording.manifest["cameras"][name]
            if source.get("placeholder", False):
                raise ValueError("Placeholder source cameras are not valid recording calibration.")
            transform = alignment @ recording.camera_transform(name, frame) @ cv_from_gl
            rotation = wp.quat_from_matrix(wp.mat33(transform[:3, :3].astype(np.float32)))
            poses.append(np.r_[transform[:3, 3], np.asarray(rotation)])
            intrinsics.append(recording.camera_intrinsics(name, size=(width, height)))
            coefficients = np.asarray(source.get("D", []), dtype=np.float32).reshape(-1)
            if len(coefficients) not in (0, 4, 5, 8, 12):
                raise ValueError(f"Unsupported {name} camera distortion model.")
            distortion.append(np.pad(coefficients, (0, 12 - len(coefficients))))
        sample = recording.manifest.get("sample_id", str(recording.path))
        return cls(
            np.asarray(poses),
            np.asarray(intrinsics),
            width,
            height,
            f"fitted native optical pair from {sample}, frame {frame}; metric accuracy unvalidated; not rectified",
            np.asarray(distortion),
            alignment.copy(),
        )

    def metadata(self) -> dict[str, Any]:
        """Return serializable calibration and its provenance."""
        return {
            "camera_order": ["left", "right"],
            "poses_camera_to_world_xyzw": self.poses.tolist(),
            "optical_convention": "opengl",
            "intrinsics": self.intrinsics.tolist(),
            "opencv_distortion": self.distortion.tolist(),
            "width": self.width,
            "height": self.height,
            "baseline_m": float(np.linalg.norm(self.poses[1, :3] - self.poses[0, :3])),
            "provenance": self.provenance,
            "world_from_recording": None if self.world_from_recording is None else self.world_from_recording.tolist(),
        }


class StereoRenderer:
    """Render ``[N,2,H,W,3]`` uint8 RGB from current physical scene snapshots.

    Geometry matches ``ParallelSutureScenes.geometry()``. The tissue surface
    topology is fixed for a run; this renderer intentionally rejects changed
    vertex counts instead of silently showing stale geometry after remeshing.
    """

    def __init__(
        self,
        geometry: dict[str, Any],
        num_envs: int,
        *,
        camera: StereoCamera | None = None,
        width: int = 96,
        height: int = 72,
        baseline: float = 0.006,
        auto_distance_scale: float = 0.65,
        device: str = "cuda:0",
        shadows: bool | None = None,
        appearance: str = "surgical",
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive.")
        if not np.isfinite(auto_distance_scale) or auto_distance_scale <= 0:
            raise ValueError("auto_distance_scale must be finite and positive.")
        if appearance not in ("minimal", "surgical"):
            raise ValueError("appearance must be 'minimal' or 'surgical'.")
        self.appearance = appearance
        self.physical_surgical = appearance == "surgical" and geometry.get("control_mode") == "physical_grasp"
        shadows = appearance == "surgical" if shadows is None else shadows
        self.num_envs = num_envs
        self.device = wp.get_device(device)
        rest = np.asarray(geometry["tissue_rest_positions"], dtype=np.float32)
        triangles = np.asarray(geometry["tissue_triangles"], dtype=np.int32)
        centerline = np.asarray(geometry["needle_centerline"], dtype=np.float32)
        radius = float(geometry["needle_radius"])
        if rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(rest).all():
            raise ValueError("tissue_rest_positions must be finite [V,3].")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
            raise ValueError("tissue_triangles must be a nonempty [F,3] array.")
        if np.any(triangles < 0) or np.any(triangles >= len(rest)):
            raise ValueError("Tissue triangles contain out-of-range particle indices.")
        if centerline.ndim != 2 or centerline.shape[1] != 3 or len(centerline) < 2 or radius <= 0:
            raise ValueError("Needle centerline requires [K,3], K>=2, and positive radius [m].")
        self.vertex_count = len(rest)
        framing = rest
        if "insertion_plan" in geometry:
            center = np.asarray(geometry["insertion_plan"]["center"])
            nearby = np.linalg.norm(rest[:, :2] - center[:2], axis=1) < 0.018
            if nearby.any():
                framing = rest[nearby]
        if "ready_pose" in geometry:
            pose = np.asarray(geometry["ready_pose"], dtype=np.float32)
            transform = wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:]))
            needle_world = np.array([wp.transform_point(transform, wp.vec3(p)) for p in centerline])
            framing = np.concatenate([framing, needle_world])
        if self.physical_surgical:
            body_poses = np.asarray(geometry["rigid_body_rest_poses"])
            tool_points = []
            for tool in geometry["grippers"]:
                for index in [tool["palm_body_index"], *tool["jaw_body_indices"]]:
                    body = wp.transform(*body_poses[index])
                    tool_points.extend(
                        np.asarray(wp.transform_point(body, wp.vec3(point))) for point in ((0, -0.008, 0), (0, 0.01, 0))
                    )
            framing = np.concatenate((framing, np.asarray(tool_points).reshape(-1, 3)))
        # The closer rig is validated for this fixed insertion workspace. Keep
        # generic render geometry at the original conservative framing.
        distance_scale = auto_distance_scale if "insertion_plan" in geometry else 1.0
        self.camera = camera or StereoCamera.auto_view(
            framing, width=width, height=height, baseline=baseline, distance_scale=distance_scale
        )
        self.width, self.height = self.camera.width, self.camera.height
        builder = newton.ModelBuilder(up_axis="Z")
        self.scene = None
        if appearance == "surgical":
            from .surgical_render import SurgicalRenderScene

            if self.physical_surgical:
                from .physical_surgical_render import PhysicalSurgicalRenderScene

                self.scene = PhysicalSurgicalRenderScene(builder, geometry, num_envs, self.device)
            else:
                self.scene = SurgicalRenderScene(builder, geometry, num_envs, self.device)
        else:
            populate_render_worlds(builder, geometry, num_envs)
        self.model = builder.finalize(device=self.device)
        self.state = self.model.state()
        self.sensor = SensorCamera(
            self.model,
            default_render_config=SensorCamera.RenderConfig(
                enable_shadows=shadows,
                enable_textures=appearance == "surgical",
                anti_aliasing=SensorCamera.AntiAliasing.SSAA
                if appearance == "surgical" and not self.physical_surgical
                else SensorCamera.AntiAliasing.NONE,
                enable_particles=False,
                enable_backface_culling=False,
                max_distance=2.0,
            ),
            load_textures=appearance == "surgical",
        )
        if appearance == "surgical":
            self.sensor.create_default_light(
                enable_shadows=shadows, direction=wp.vec3(-0.45, 0.1, -1.0), color=(0.95, 0.92, 0.90)
            )
            self.sensor.set_ambient_light((0.23, 0.25, 0.28), (0.12, 0.10, 0.10))
        else:
            self.sensor.create_default_light(enable_shadows=shadows, direction=wp.vec3(-0.3, 0.3, -1.0))
        camera_poses = np.repeat(self.camera.poses[:, None, :], num_envs, axis=1)
        self.camera_transforms = [wp.array(poses, dtype=wp.transform, device=self.device) for poses in camera_poses]
        self.camera_rays = []
        sample_scale = 2 if self.physical_surgical else 1
        for eye in range(2):
            k = self.camera.intrinsics[eye]
            # OpenCV stores k1,k2,p1,p2,k3,k4,k5,k6,s1,s2,s3,s4.
            names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")
            distortion = dict(zip(names, self.camera.distortion[eye].tolist(), strict=True))
            rays = SensorCamera.compute_camera_rays_pinhole_opencv(
                self.width * sample_scale,
                self.height * sample_scale,
                float(k[0, 0] * sample_scale),
                float(k[1, 1] * sample_scale),
                # Newton rays use pixel corners (.5 for first pixel), while
                # OpenCV calibration uses integer centers (0 for first pixel).
                float((k[0, 2] + 0.5) * sample_scale),
                float((k[1, 2] + 0.5) * sample_scale),
                sample_count=4 if appearance == "surgical" and not self.physical_surgical else 1,
                device=self.device,
                **distortion,
            )
            self.camera_rays.append(rays)
        self._colors = [self.sensor.allocate_image_color(num_envs, self.width, self.height) for _ in range(2)]
        self._depth = [self.sensor.allocate_image_depth(num_envs, self.width, self.height) for _ in range(2)]
        if self.physical_surgical:
            shape = (num_envs, self.height * 2, self.width * 2)
            self._sample_hdr = [wp.empty(shape, dtype=wp.vec3, device=self.device) for _ in range(2)]
            self._sample_normals = [wp.empty(shape, dtype=wp.vec3, device=self.device) for _ in range(2)]
            self._sample_shapes = [wp.empty(shape, dtype=wp.uint32, device=self.device) for _ in range(2)]
            self._sample_depth = [wp.empty(shape, dtype=float, device=self.device) for _ in range(2)]
            materials = np.full(self.model.shape_count, -1, dtype=np.float32)
            for index, roughness in self.scene.metal_shapes:
                materials[index] = roughness
            self._metal_roughness = wp.array(materials, dtype=float, device=self.device)

    def render(self, observations: list[dict[str, Any]]) -> np.ndarray:
        """Ray trace both eyes from the same physical timestep in every world."""
        if len(observations) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} observations, got {len(observations)}.")
        positions = np.asarray([obs["tissue_positions"] for obs in observations], dtype=np.float32)
        poses = np.asarray([obs["needle_pose"] for obs in observations], dtype=np.float32)
        if positions.shape != (self.num_envs, self.vertex_count, 3) or poses.shape != (self.num_envs, 7):
            raise ValueError("Snapshot geometry changed shape; recreate the renderer after remeshing.")
        if not np.isfinite(positions).all() or not np.isfinite(poses).all():
            raise ValueError("Cannot render nonfinite physical state.")
        if self.scene is None:
            self.state.particle_q.assign(positions.reshape(-1, 3))
            self.state.body_q.assign(poses)
        else:
            self.scene.update(self.state, observations, positions, poses)
        self.model.bvh_refit_shapes(self.state)
        self.model.bvh_refit_particles(self.state)
        for eye in range(2):
            if self.physical_surgical:
                from .metal_render import resolve_metal_samples

                self.sensor.update(
                    self.state,
                    self.camera_transforms[eye],
                    self.camera_rays[eye],
                    hdr_color_image=self._sample_hdr[eye],
                    normal_image=self._sample_normals[eye],
                    shape_index_image=self._sample_shapes[eye],
                    depth_image=self._sample_depth[eye],
                    clear_data=SensorCamera.ClearData(clear_depth=-1.0),
                    sync_deformables=eye == 0,
                )
                wp.launch(
                    resolve_metal_samples,
                    (self.num_envs, self.height, self.width),
                    [
                        self._sample_hdr[eye],
                        self._sample_normals[eye],
                        self._sample_shapes[eye],
                        self._sample_depth[eye],
                        self.camera_rays[eye],
                        self.camera_transforms[eye],
                        self._metal_roughness,
                        self._colors[eye],
                        self._depth[eye],
                    ],
                    device=self.device,
                )
                continue
            self.sensor.update(
                self.state,
                self.camera_transforms[eye],
                self.camera_rays[eye],
                color_image=self._colors[eye],
                depth_image=self._depth[eye],
                clear_data=SensorCamera.ClearData(
                    clear_color=0xFF25201E if self.appearance == "minimal" else 0xFF5E5742, clear_depth=-1.0
                ),
                sync_deformables=eye == 0,
            )
        packed = np.stack([color.numpy() for color in self._colors], axis=1)
        return np.stack([(packed >> shift).astype(np.uint8) for shift in (0, 8, 16)], axis=-1)

    def appearance_metadata(self) -> dict[str, Any]:
        """Versioned image contract stored with camera policy checkpoints."""
        return {"mode": self.appearance, "version": 2 if self.physical_surgical else 1}

    def advance_visuals(self, observations: list[dict[str, Any]]) -> None:
        """Consume each accepted physical step when video frames are subsampled.

        Rasterization may be skipped; visual thread dynamics must still see
        each boundary state. A subsequent render at this same time is idempotent.
        """
        if self.scene is not None and self.scene.thread is not None:
            self.scene.thread.update(observations)

    def scene_metadata(self) -> dict[str, Any]:
        """Describe visible assets and distinguish presentation from physics."""
        return {"scope": "active FEM + needle only"} if self.scene is None else self.scene.metadata()

    def diagnostics(self) -> dict[str, Any]:
        return {} if self.scene is None else self.scene.diagnostics()

    def depth(self) -> np.ndarray:
        """Return the most recently rendered ray-hit distances [m], negative on miss."""
        return np.stack([depth.numpy() for depth in self._depth], axis=1)

    def save_preview(self, observations: list[dict[str, Any]], path: str | Path, *, max_envs: int = 8) -> Path:
        """Save rows of actual left/right images as a PNG for inspection."""
        from PIL import Image

        images = self.render(observations)[:max_envs]
        mosaic = np.concatenate([np.concatenate(pair, axis=1) for pair in images], axis=0)
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mosaic).save(output)
        return output
