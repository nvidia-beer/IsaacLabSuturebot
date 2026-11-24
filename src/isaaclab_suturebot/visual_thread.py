"""Live one-way thread dynamics for presentation, separate from task physics.

The accepted needle tail prescribes the head of an ANCF thread. Gravity,
bending, stretch, surface friction and full-pad contact are solved by the
source SolverThread. Reactions are discarded: no force reaches the worker
needle or FEM, and no eyelet, puncture-track constraint or suture is invented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from newton_solver_suturebot import SolverThread, ThreadModel, ThreadTissueCoupling
from newton_solver_suturebot.examples._thread_pins import bridge, lay_along_path, serpentine
from newton_solver_suturebot.examples._thread_view import _sample_centerline

from .clearance import active_reference_indices, point_array, unit_pose


@wp.kernel(enable_backward=False)
def _prescribe_head(point: wp.vec3d, slope: wp.vec3d, boundary: wp.array[wp.float64]):
    for axis in range(3):
        boundary[axis] = point[axis]
        boundary[axis + 3] = slope[axis]


@dataclass
class _World:
    solver: SolverThread
    contact: ThreadTissueCoupling
    particles: wp.array
    discarded_force: wp.array
    centers: wp.array
    nodes: wp.array
    time: float
    reset_count: int
    pose: np.ndarray
    tissue: np.ndarray
    steps: int = 0


class VisualThread:
    """Independent visual thread per world; update only from accepted snapshots.

    ``update`` returns float32 ``[N, 181, 3]`` centerlines. Each first snapshot
    or changed ``reset_count`` initializes loose thread at that observed pose.
    Later snapshots advance physical thread time in at most 1/240 s intervals;
    only the observed boundary/tissue endpoints are interpolated. Rendering the
    same snapshot twice never advances time. Skips over 0.25 s fail explicitly.
    The thread may appear in camera observations, but its reaction forces and
    state never alter worker physics, task decisions or rewards.
    """

    radius = 1.5e-4
    elements = 90
    length = 0.18
    samples = 2
    max_step = 1.0 / 240.0
    max_interval = 0.25

    def __init__(self, geometry, num_envs, device="cuda:0"):
        if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs, self.device = num_envs, wp.get_device(device)
        self.rest = point_array(geometry["tissue_rest_positions"], "tissue rest").copy()
        self.reference = point_array(geometry["reference_positions"], "full pad").copy()
        self.triangles = np.asarray(geometry["reference_triangles"], dtype=np.int32)
        if (
            self.triangles.ndim != 2
            or self.triangles.shape[1] != 3
            or not len(self.triangles)
            or self.triangles.min() < 0
            or self.triangles.max() >= len(self.reference)
        ):
            raise ValueError("Full-pad triangles must be valid [F,3] indices")
        if "active_reference_indices" in geometry:
            ids = np.asarray(geometry["active_reference_indices"])
            if (
                ids.shape != (len(self.rest),)
                or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0)
                or np.any(ids >= len(self.reference))
                or len(np.unique(ids)) != len(ids)
            ):
                raise ValueError("Supplied active-reference mapping must contain unique valid vertex indices")
            if not np.array_equal(self.reference[ids], self.rest):
                raise ValueError("Supplied active-reference mapping does not match the authored pad")
            self.active_ids = ids.astype(np.int32, copy=True)
        else:
            self.active_ids = active_reference_indices(self.rest, self.reference)
        centerline = point_array(geometry["needle_centerline"], "needle centerline")
        self.tail = centerline[-1].copy()
        self.tangent = centerline[-1] - centerline[-2]
        if np.linalg.norm(self.tangent) <= 1e-12:
            raise ValueError("Needle tail segment must have nonzero length")
        self.tangent /= np.linalg.norm(self.tangent)
        self.model = newton.ModelBuilder().finalize(device=self.device)
        straight = np.zeros((self.elements + 1, 3))
        straight[:, 0] = np.linspace(0, self.length, len(straight))
        self.thread_model = ThreadModel.create(
            straight, young_modulus=2e6, radius=self.radius, density=1140.0, device=self.device
        )
        self.worlds: list[_World | None] = [None] * num_envs

    def _head(self, pose):
        rotation = wp.quat(pose[3:])
        point = np.asarray(wp.quat_rotate(rotation, wp.vec3(self.tail))) + pose[:3]
        tangent = np.asarray(wp.quat_rotate(rotation, wp.vec3(self.tangent)))
        return np.r_[point, tangent]

    def _initial_coordinates(self, head, tissue):
        pad = self.reference.copy()
        pad[self.active_ids] = tissue
        low, high = pad.min(0), pad.max(0)
        spacing = self.length / self.elements
        inset = 2 * spacing
        if np.any(high[:2] - low[:2] <= 4 * inset):
            raise ValueError("Full pad is too small for the visual thread's loose rows")
        height = high[2] + 2 * self.radius
        candidates = []
        for axis in (0, 1):
            other = 1 - axis
            for side in (-1, 1):
                for turn in (0.005, 0.003, 0.0015):
                    along = np.eye(3)[axis]
                    across = side * np.eye(3)[other]
                    start = np.array([low[0] + inset, low[1] + inset, height])
                    if side < 0:
                        start[other] = high[other] - inset
                    start[axis] += turn
                    row_length = high[axis] - low[axis] - 2 * (inset + turn)
                    if row_length <= spacing:
                        continue
                    rows = serpentine(start, along, across, row_length, turn, self.length, spacing / 2)
                    lead = bridge(head[:3] + spacing * head[3:], head[3:], start, along, spacing / 2)
                    path = np.vstack((head[:3], lead, rows[1:]))
                    q = lay_along_path(path, self.elements + 1, spacing)
                    # The tail/lead may sit above an edge; the loose portion
                    # must fit on the authored full pad at initialization.
                    lead_length = np.linalg.norm(np.diff(path[: len(lead) + 1], axis=0), axis=1).sum()
                    loose = q[min(self.elements, math.ceil(lead_length / spacing)) :, :2]
                    if np.any(loose < low[:2] + self.radius) or np.any(loose > high[:2] - self.radius):
                        continue
                    q[0] = head
                    candidates.append((lead_length, -turn, q))
        if not candidates:
            raise ValueError("The visual thread's loose rows do not fit the full pad")
        return min(candidates, key=lambda item: item[:2])[2]

    def _new_world(self, pose, tissue, time, reset_count):
        solver = SolverThread(
            self.model,
            self.thread_model,
            gravity=(0, 0, -9.81),
            mass_damping=2.0,
            max_iterations=2,
            tolerance=1e-7,
            contact_distance=self.radius,
            contact_stiffness=20.0,
            contact_smoothing=0.1 * self.radius,
            friction=0.2,
            self_contact=True,
        )
        solver.q.assign(self._initial_coordinates(self._head(pose), tissue).reshape(-1))
        solver.boundary_q.assign(solver.q)
        contact = ThreadTissueCoupling(
            solver,
            self.reference,
            self.triangles,
            np.empty((0, 4), dtype=np.int32),
            self.active_ids,
            tissue_stiffness=5.0,
            contact_margin=0.005,
            max_tracks=1,
        )
        return _World(
            solver,
            contact,
            wp.array(tissue, dtype=wp.vec3, device=self.device),
            wp.zeros(len(tissue), dtype=wp.vec3, device=self.device),
            wp.empty(self.elements * self.samples + 1, dtype=wp.vec3, device=self.device),
            wp.empty(self.elements + 1, dtype=wp.vec3, device=self.device),
            time,
            reset_count,
            pose.copy(),
            tissue.copy(),
        )

    @staticmethod
    def _snapshot(observation):
        pose = unit_pose(observation["needle_pose"])
        tissue = point_array(observation["tissue_positions"], "accepted tissue")
        time = observation.get("physical_time_s", observation.get("diagnostics", {}).get("physical_time_s"))
        reset = observation.get("reset_count")
        if not isinstance(reset, (int, np.integer)) or isinstance(reset, bool) or reset < 0:
            raise ValueError("Visual thread needs a nonnegative integer reset_count")
        if time is None or not np.isfinite(time) or time < 0:
            raise ValueError("Visual thread needs finite nonnegative physical_time_s")
        return pose, tissue, float(time), int(reset)

    def update(self, observations):
        if len(observations) != self.num_envs:
            raise ValueError("One accepted snapshot is required per visual thread world")
        snapshots = [self._snapshot(item) for item in observations]
        # Validate the entire batch before changing any world.
        for world, (pose, tissue, time, reset) in zip(self.worlds, snapshots, strict=True):
            if tissue.shape != self.rest.shape:
                raise ValueError("Accepted tissue topology changed")
            if world is None or reset != world.reset_count:
                continue
            delta = time - world.time
            if delta < -1e-10 or delta > self.max_interval + 1e-10:
                raise ValueError("Visual thread time went backwards or skipped more than 0.25 s; reset explicitly")
            if abs(delta) <= 1e-10 and (
                not np.array_equal(pose, world.pose) or not np.array_equal(tissue, world.tissue)
            ):
                raise ValueError("Accepted geometry changed without advancing physical time or reset_count")
        result = []
        for index, (pose, tissue, time, reset) in enumerate(snapshots):
            world = self.worlds[index]
            if world is None or reset != world.reset_count:
                world = self.worlds[index] = self._new_world(pose, tissue, time, reset)
            delta = time - world.time
            count = max(0, math.ceil(delta / self.max_step - 1e-8))
            if count:
                dt = delta / count
                for step in range(1, count + 1):
                    fraction = step / count
                    intermediate = (1 - fraction) * world.pose + fraction * pose
                    target_q = pose[3:] if world.pose[3:] @ pose[3:] >= 0 else -pose[3:]
                    intermediate[3:] = (1 - fraction) * world.pose[3:] + fraction * target_q
                    intermediate[3:] /= np.linalg.norm(intermediate[3:])
                    head = self._head(intermediate)
                    wp.launch(
                        _prescribe_head,
                        1,
                        [wp.vec3d(head[:3]), wp.vec3d(head[3:]), world.solver.boundary_q],
                        device=self.device,
                    )
                    world.particles.assign((1 - fraction) * world.tissue + fraction * tissue)
                    world.contact.update(world.particles)
                    world.solver.step(None, None, None, None, dt)
                    # This updates contact anchors. The resulting reaction is
                    # stored only in a private buffer, never a worker state.
                    world.discarded_force.zero_()
                    world.contact.add_forces(world.discarded_force)
                    world.steps += 1
                world.pose, world.tissue, world.time = pose.copy(), tissue.copy(), time
            wp.launch(
                _sample_centerline,
                len(world.centers),
                [world.solver.q, self.thread_model.lengths, self.samples, world.centers, world.nodes],
                device=self.device,
            )
            centers = world.centers.numpy().copy()
            if not np.isfinite(centers).all():
                raise RuntimeError(f"Nonfinite visual thread state in world {index}")
            result.append(centers)
        return np.stack(result)

    def metadata(self):
        return {
            "scope": "visual-only one-way ANCF dynamics; not coupled suturing physics or policy success evidence",
            "source_solver": "newton_solver_suturebot.SolverThread",
            "needle_attachment": "hard-prescribed actual accepted tail and tangent",
            "surface": "full reference pad with accepted active FEM vertices; penalty contact and friction",
            "tissue_force_feedback": False,
            "needle_force_feedback": False,
            "eyelets": False,
            "puncture_track_constraints": False,
            "needle_shaft_collision": False,
            "radius_m": self.radius,
            "length_m": self.length,
            "elements": self.elements,
            "samples_per_element": self.samples,
            "max_substep_s": self.max_step,
            "max_observation_interval_s": self.max_interval,
            "newton_updates": 2,
            "young_modulus_Pa": 2e6,
            "density_kg_m3": 1140.0,
            "mass_damping_per_s": 2.0,
            "contact_stiffness_N_m": 20.0,
            "contact_friction": 0.2,
            "gravity_m_s2": [0, 0, -9.81],
            "initialization": "loose rows at first observed pose or changed reset_count; not pre-settled",
        }

    def diagnostics(self):
        return [
            None
            if world is None
            else {
                "physical_time_s": world.time,
                "reset_count": world.reset_count,
                "visual_substeps": world.steps,
                "maximum_speed_m_s": float(np.linalg.norm(world.solver.qd.numpy().reshape(-1, 6)[:, :3], axis=1).max()),
                "maximum_contact_force_N": float(np.linalg.norm(world.solver.contact_force.numpy(), axis=1).max()),
            }
            for world in self.worlds
        ]
