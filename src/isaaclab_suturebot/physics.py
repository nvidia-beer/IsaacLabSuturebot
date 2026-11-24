"""Isaac Lab Newton manager for independently solved coupled suturing worlds.

Each worker runs the source MuJoCo needle plus custom FEM tissue solver. Isaac
Lab calls this manager through its ordinary physics lifecycle. The canonical
Newton model mirrors accepted worker states for scene queries/visualization;
no second solver integrates that mirror. Host IPC prevents CUDA graph capture.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonManager, NewtonSolverCfg
from newton.solvers import SolverBase

from isaaclab_suturebot.control import action_dimension, validate_control_mode


class SutureWorkerSolver(SolverBase):
    """Dispatch one synchronous physics interval to concurrent coupled solvers."""

    def __init__(self, model, pool):
        super().__init__(model)
        self.pool = pool
        self.control_mode = validate_control_mode(getattr(pool.config, "control_mode", "free_needle"))
        self.actions = np.zeros((pool.num_envs, action_dimension(self.control_mode)), dtype=np.float32)
        self.observations = pool.observe()
        self.step_count = 0

    def synchronize_state(self, state) -> None:
        positions = np.asarray([obs["tissue_positions"] for obs in self.observations], dtype=np.float32)
        velocities = np.asarray([obs["tissue_velocities"] for obs in self.observations], dtype=np.float32)
        if self.control_mode == "physical_grasp":
            poses = np.asarray([obs["rigid_body_poses"] for obs in self.observations], dtype=np.float32)
            twists = np.asarray([obs["rigid_body_velocities"] for obs in self.observations], dtype=np.float32)
            if (
                poses.ndim != 3
                or poses.shape[0] != self.pool.num_envs
                or poses.shape[-1] != 7
                or twists.shape != (*poses.shape[:2], 6)
            ):
                raise ValueError("Physical grasp requires independent [world,body,pose/twist] state")
            poses, twists = poses.reshape(-1, 7), twists.reshape(-1, 6)
        else:
            poses = np.asarray([obs["needle_pose"] for obs in self.observations], dtype=np.float32)
            twists = np.asarray([obs["needle_velocity"] for obs in self.observations], dtype=np.float32)
        if poses.shape != (self.model.body_count, 7) or not np.isfinite(poses).all() or not np.isfinite(twists).all():
            raise ValueError("Worker body state must match the explicit native mirror layout")
        state.particle_q.assign(positions.reshape(-1, 3))
        state.particle_qd.assign(velocities.reshape(-1, 3))
        state.body_q.assign(poses)
        state.body_qd.assign(twists)
        # Each mirrored body is a free joint. Keeping q synchronized also makes
        # generic Newton FK consistent with the solver's accepted body pose.
        state.joint_q.assign(poses.reshape(-1))
        state.joint_qd.assign(twists.reshape(-1))

    def step(self, state_in, state_out, control, contacts, dt):
        if not np.isclose(dt, self.pool.config.frame_dt, rtol=1e-6, atol=1e-9):
            raise ValueError("Isaac Lab physics timestep must equal the worker control interval.")
        self.observations = self.pool.step(self.actions)
        self.synchronize_state(state_out)
        self.step_count += 1

    def reset_worlds(self, ids):
        ids = list(map(int, ids))
        if ids:
            result = self.pool.reset(ids)
            for env_id, observation in zip(ids, result, strict=True):
                self.observations[env_id] = observation
                self.actions[env_id] = 0


def populate_worker_worlds(builder, geometry, num_envs, *, control_mode):
    """Mirror explicit body order without imposing physical joints or attachments.

    These free kinematic bodies are only state mirrors; worker MuJoCo joints
    and contact forces exclusively determine the accepted poses. Original needle/tool CAD is attached to the corresponding independent
    mirror bodies for inspection. The separate stereo model also displays the
    physical thread; this native mirror retains only active tissue particles.
    """
    from isaaclab_suturebot.rendering import populate_render_worlds

    if validate_control_mode(control_mode) == "free_needle":
        populate_render_worlds(builder, geometry, num_envs)
        return
    labels = geometry["rigid_body_labels"]
    poses = np.asarray(geometry["rigid_body_rest_poses"], dtype=np.float32)
    needle_index = geometry["needle_body_index"]
    if not labels or len(set(labels)) != len(labels) or poses.shape != (len(labels), 7) or not np.isfinite(poses).all():
        raise ValueError("Physical grasp geometry requires unique body labels and finite rest poses")
    if type(needle_index) is not int or not 0 <= needle_index < len(labels):
        raise ValueError("Physical grasp geometry requires an explicit needle body index")
    rest = np.asarray(geometry["tissue_rest_positions"], dtype=np.float32)
    triangles = np.asarray(geometry["tissue_triangles"], dtype=np.int32)
    from isaaclab_suturebot.visual_scene import load_dvrk_tool, load_needle_visual, physical_tool_parts

    needle = load_needle_visual(geometry.get("needle_visual_asset"))
    body_meshes = {index: [] for index in range(len(labels))}
    body_meshes[needle_index].extend(mesh.to_newton_mesh() for mesh in needle.meshes)
    for assembly in geometry.get("grippers", []):
        asset = load_dvrk_tool(
            instrument=assembly["instrument"],
            jaw_opening=0,
            shaft_length_m=assembly.get("parameters", {}).get("shaft_length_m"),
        )
        for index, mesh in physical_tool_parts(asset, assembly, body_count=len(labels)):
            body_meshes[index].append(mesh.to_newton_mesh())
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    for env_id in range(num_envs):
        builder.begin_world()
        offset = builder.particle_count
        builder.add_particles(rest, np.zeros_like(rest), np.zeros(len(rest)))
        builder.add_triangles(*(triangles + offset).T, color=(0.73, 0.39, 0.43))
        for index, (label, pose) in enumerate(zip(labels, poses, strict=True)):
            body = builder.add_body(
                xform=wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:])),
                is_kinematic=True,
                label=f"{label}_{env_id}",
            )
            for mesh in body_meshes[index]:
                # Mesh-authored metallic/roughness materials reach Newton GL;
                # no collision capsule chain remains visible over needle CAD.
                builder.add_shape_mesh(body, mesh=mesh, cfg=shape_cfg)
        builder.end_world()


class NewtonSutureManager(NewtonManager):
    """Select the concurrent MuJoCo/custom-FEM adapter using solver_cfg.class_type."""

    _pool = None

    @classmethod
    def register_pool(cls, pool):
        if cls._pool is not None and cls._pool is not pool:
            raise RuntimeError("Another suturing pool is already registered.")
        cls._pool = pool

    @classmethod
    def _build_solver(cls, model, solver_cfg):
        if cls._pool is None:
            raise RuntimeError("Register the physical worker pool during environment scene setup.")
        NewtonManager._solver = SutureWorkerSolver(model, cls._pool)
        NewtonManager._use_single_state = True
        NewtonManager._needs_collision_pipeline = False
        NewtonManager._supports_rigid_body_force_input = False

    @classmethod
    def _eval_fk_impl(cls, world_reset_mask, fk_mask):
        # Worker state is authoritative; this sync does not advance physics.
        cls._solver.synchronize_state(cls.backend.state_0)

    @classmethod
    def _supports_cuda_graph_capture(cls):
        return False

    @classmethod
    def _solver_specific_clear(cls):
        if cls._pool is not None:
            cls._pool.close()
        cls._pool = None


@configclass
class SutureSolverCfg(NewtonSolverCfg):
    class_type: type = NewtonSutureManager
    solver_type: str = "suturebot_mujoco_fem_workers"
