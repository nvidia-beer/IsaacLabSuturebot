"""Presentation geometry for the live stereo view, independent of task physics.

The original distal dVRK CAD is posed with an illustrative fixed needle grasp.
No robot articulation or gripping force is simulated by this module.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

from .visual_geometry import FullSurfaceGeometry
from .visual_scene import load_dvrk_tool
from .visual_thread import VisualThread


def tube_vertices(centerlines, radius, sides=8):
    """Build physical-radius rings with transported, continuous cross sections."""
    points = np.asarray(centerlines, dtype=np.float64)
    if (
        points.ndim != 3
        or points.shape[0] < 1
        or points.shape[1] < 2
        or points.shape[2] != 3
        or not np.isfinite(points).all()
    ):
        raise ValueError("Thread centerlines must be finite [N,K,3], N>=1, K>=2")
    if not np.isscalar(radius) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Tube radius must be finite and positive")
    if not isinstance(sides, (int, np.integer)) or isinstance(sides, bool) or sides < 3:
        raise ValueError("A tube requires at least three integer sides")
    tangents = np.empty_like(points)
    tangents[:, 1:-1] = points[:, 2:] - points[:, :-2]
    tangents[:, 0] = points[:, 1] - points[:, 0]
    tangents[:, -1] = points[:, -1] - points[:, -2]
    norm = np.linalg.norm(tangents, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-12):
        raise ValueError("Thread centerline has a degenerate tangent")
    tangents /= norm
    normal = np.empty_like(tangents)
    axis = np.eye(3)[np.argmin(np.abs(tangents[:, 0]), axis=1)]
    normal[:, 0] = np.cross(tangents[:, 0], axis)
    normal[:, 0] /= np.linalg.norm(normal[:, 0], axis=-1, keepdims=True)
    for index in range(1, points.shape[1]):
        previous, current = tangents[:, index - 1], tangents[:, index]
        previous_normal = normal[:, index - 1]
        denominator = 1 + np.sum(previous * current, axis=1)
        # Minimal rotation from the previous tangent to the next. An exact
        # reversal has no unique transported frame; retaining the previous
        # normal gives a valid half-turn without introducing NaNs.
        factor = np.divide(
            np.sum(previous_normal * current, axis=1),
            denominator,
            out=np.zeros(len(points)),
            where=denominator > 1e-10,
        )
        transported = previous_normal - factor[:, None] * (previous + current)
        transported -= np.sum(transported * current, axis=1)[:, None] * current
        transported /= np.linalg.norm(transported, axis=1, keepdims=True)
        normal[:, index] = transported
    binormal = np.cross(tangents, normal)
    angles = np.arange(sides) * (2 * np.pi / sides)
    rings = points[:, :, None] + radius * (
        normal[:, :, None] * np.cos(angles)[None, None, :, None]
        + binormal[:, :, None] * np.sin(angles)[None, None, :, None]
    )
    return rings.astype(np.float32).reshape(len(points), -1, 3)


def tube_triangles(count, sides=8):
    """Outward-wound side faces, with one open boundary ring at each end."""
    if (
        any(not isinstance(value, (int, np.integer)) or isinstance(value, bool) for value in (count, sides))
        or count < 2
        or sides < 3
    ):
        raise ValueError("Tube topology requires integer count>=2 and sides>=3")
    rings, sectors = np.meshgrid(np.arange(count - 1), np.arange(sides), indexing="ij")
    a = rings * sides + sectors
    b = rings * sides + (sectors + 1) % sides
    return np.stack((np.stack((a, b, b + sides), -1), np.stack((a, b + sides, a + sides), -1)), -2).reshape(-1, 3)


def _tool_rotation(outward, across):
    y = -np.asarray(outward, dtype=float)
    across = np.asarray(across, dtype=float)
    if y.shape != (3,) or across.shape != (3,) or not np.isfinite([y, across]).all() or np.linalg.norm(y) < 1e-12:
        raise ValueError("Tool frame requires finite nonzero directions")
    y /= np.linalg.norm(y)
    x = across - np.dot(across, y) * y
    if np.linalg.norm(x) < 1e-12:
        raise ValueError("Tool frame directions cannot be parallel")
    x /= np.linalg.norm(x)
    return np.column_stack((x, y, np.cross(x, y)))


def _transform(position, rotation):
    return wp.transform(wp.vec3(position), wp.quat_from_matrix(wp.mat33(rotation)))


class SurgicalRenderScene:
    """Full native pad, two distal tools, physical needle and one-way thread."""

    def __init__(self, builder, geometry, num_envs, device):
        self.num_envs = num_envs
        self.surface = FullSurfaceGeometry(geometry)
        # Toy/generic meshes can still exercise full-surface rendering without
        # inventing a pad or dynamics they do not supply.
        self.thread = VisualThread(geometry, num_envs, device) if "reference_positions" in geometry else None
        self.thread_point_count = 0 if self.thread is None else self.thread.elements * self.thread.samples + 1
        self.thread_vertex_count = self.thread_point_count * 8
        self.particles_per_world = len(self.surface.rest_positions) + self.thread_vertex_count
        self.has_tools = "ready_pose" in geometry and "insertion_plan" in geometry
        self.assets = []
        self.body_indices = []
        self.forceps_indices = []
        self.forceps_rotation = _tool_rotation([0, 1, 0.15], [1, 0, 0])
        self.forceps_offset = np.array([0.012, 0.007, 0.004])
        self.bite = np.array([0, 0.006, 0])
        self.default_exit = np.asarray(geometry.get("exit_position", [0, 0, 0])).copy()
        cfg = newton.ModelBuilder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        centerline = np.asarray(geometry["needle_centerline"])
        if (
            centerline.ndim != 2
            or centerline.shape[1] != 3
            or len(centerline) < 2
            or not np.isfinite(centerline).all()
            or np.any(np.linalg.norm(np.diff(centerline, axis=0), axis=1) <= 1e-12)
        ):
            raise ValueError("Needle centerline must contain finite distinct consecutive points")
        tool_meshes = []
        if self.has_tools:
            self.assets = [load_dvrk_tool(instrument="PSM1"), load_dvrk_tool(instrument="PSM2", jaw_opening=0.35)]
            tool_meshes = [[mesh.to_newton_mesh() for mesh in asset.meshes] for asset in self.assets]
            ready = np.asarray(geometry["ready_pose"])
            r = np.asarray(wp.quat_to_matrix(wp.quat(ready[3:]))).reshape(3, 3)
            index = int(0.7 * (len(centerline) - 1))
            tangent = centerline[min(index + 1, len(centerline) - 1)] - centerline[max(index - 1, 0)]
            tool_rotation = _tool_rotation(r.T @ np.array([0, -1, 0.15]), tangent)
            tool_pose = _transform(centerline[index] - tool_rotation @ self.bite, tool_rotation)
            self.grasp_metadata = {
                "needle_local_grasp_point_m": centerline[index].tolist(),
                "needle_from_wrist_yaw_xyzw": np.asarray(tool_pose, dtype=float).tolist(),
                "forceps_jaw_opening_rad": 0.35,
                "forceps_initial_exit_offset_m": self.forceps_offset.tolist(),
                "forceps_world_rotation": self.forceps_rotation.tolist(),
            }
        low, high = self.surface.rest_positions.min(0), self.surface.rest_positions.max(0)
        drape_center = (low + high) / 2
        drape_center[2] = low[2] - 0.002
        for world in range(num_envs):
            builder.begin_world()
            offset = builder.particle_count
            rest = self.surface.rest_positions
            builder.add_particles(rest, np.zeros_like(rest), np.zeros(len(rest)))
            builder.add_triangles(*(self.surface.triangles + offset).T, color=(0.86, 0.48, 0.40))
            if self.thread is not None:
                # Valid placeholder tube; replaced by the actual solver state
                # before either eye is rendered.
                line = np.column_stack(
                    (np.linspace(0, 0.18, self.thread_point_count), np.zeros((self.thread_point_count, 2)))
                )
                vertices = tube_vertices(line[None], self.thread.radius)[0]
                thread_offset = builder.particle_count
                builder.add_particles(vertices, np.zeros_like(vertices), np.zeros(len(vertices)))
                builder.add_triangles(
                    *(tube_triangles(self.thread_point_count) + thread_offset).T, color=(0.19, 0.09, 0.29)
                )
            needle = builder.add_body(is_kinematic=True, label=f"needle_{world}")
            self.body_indices.append(needle)
            for start, end in zip(centerline[:-1], centerline[1:], strict=True):
                delta = end - start
                length = float(np.linalg.norm(delta))
                rotation = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(delta / length))
                builder.add_shape_capsule(
                    needle,
                    xform=wp.transform(wp.vec3((start + end) / 2), rotation),
                    radius=float(geometry["needle_radius"]),
                    half_height=length / 2,
                    cfg=cfg,
                    color=(0.76, 0.78, 0.80),
                )
            if self.has_tools:
                for part in tool_meshes[0]:
                    builder.add_shape_mesh(needle, mesh=part, xform=tool_pose, cfg=cfg)
                forceps = builder.add_body(is_kinematic=True, label=f"forceps_{world}")
                self.forceps_indices.append(forceps)
                for part in tool_meshes[1]:
                    builder.add_shape_mesh(forceps, mesh=part, cfg=cfg)
            # A real surface supplies background depth and contact shadows.
            # It is presentation geometry; it adds no worker contacts.
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(drape_center), wp.quat_identity()),
                hx=0.20,
                hy=0.20,
                hz=0.001,
                cfg=cfg,
                color=(0.16, 0.34, 0.37),
            )
            builder.end_world()

    def update(self, state, observations, positions, poses):
        surface = self.surface.update(positions)
        if self.thread is not None:
            centers = self.thread.update(observations)
            surface = np.concatenate((surface, tube_vertices(centers, self.thread.radius)), axis=1)
        state.particle_q.assign(surface.reshape(-1, 3))
        bodies = np.zeros((len(self.body_indices) + len(self.forceps_indices), 7), dtype=np.float32)
        bodies[self.body_indices] = poses
        for index in self.forceps_indices:
            tip = self.default_exit + self.forceps_offset
            transform = _transform(tip - self.forceps_rotation @ self.bite, self.forceps_rotation)
            bodies[index] = np.asarray(transform)
        state.body_q.assign(bodies)

    def metadata(self):
        return {
            "tissue": "full native exterior; active surface follows accepted FEM state, remaining regions stay fixed",
            "tissue_surface_vertices": len(self.surface.rest_positions),
            "tissue_surface_triangles": len(self.surface.triangles),
            "tissue_material": "bundled constant phantom diffuse color; no photographic texture",
            "tools": [asset.metadata for asset in self.assets],
            "tool_motion": "illustrative fixed needle-driver grasp; open forceps stays at its initial geometry-based placement and does not follow privileged observations; no articulation/contact forces",
            "tool_placement": self.grasp_metadata if self.has_tools else None,
            "full_robot_arms": False,
            "camera_rig_geometry": False,
            "thread": None if self.thread is None else self.thread.metadata(),
            "background": "synthetic teal support surface beneath the pad, presentation only",
            "lighting": "directional and hemispheric ambient; shadow enablement controlled by StereoRenderer; diffuse camera shader",
            "pbr_material_limit": "CAD material properties retained on source meshes; camera shader uses diffuse color, not metallic reflections",
        }

    def diagnostics(self):
        return {"visual_thread": [] if self.thread is None else self.thread.diagnostics()}
