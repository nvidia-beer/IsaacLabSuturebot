"""Isaac Lab Newton manager for independently solved coupled suturing worlds.

Each worker runs the source MuJoCo needle plus custom FEM tissue solver. Isaac
Lab calls this manager through its ordinary physics lifecycle. The canonical
Newton model mirrors accepted worker states for scene queries/visualization;
no second solver integrates that mirror. Host IPC prevents CUDA graph capture.
"""

from __future__ import annotations

import numpy as np
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonManager, NewtonSolverCfg
from newton.solvers import SolverBase


class SutureWorkerSolver(SolverBase):
    """Dispatch one synchronous physics interval to concurrent coupled solvers."""

    def __init__(self, model, pool):
        super().__init__(model)
        self.pool = pool
        self.actions = np.zeros((pool.num_envs, 6), dtype=np.float32)
        self.observations = pool.observe()
        self.step_count = 0

    def synchronize_state(self, state) -> None:
        positions = np.asarray([obs["tissue_positions"] for obs in self.observations], dtype=np.float32)
        velocities = np.asarray([obs["tissue_velocities"] for obs in self.observations], dtype=np.float32)
        poses = np.asarray([obs["needle_pose"] for obs in self.observations], dtype=np.float32)
        twists = np.asarray([obs["needle_velocity"] for obs in self.observations], dtype=np.float32)
        state.particle_q.assign(positions.reshape(-1, 3))
        state.particle_qd.assign(velocities.reshape(-1, 3))
        state.body_q.assign(poses)
        state.body_qd.assign(twists)
        # Each render needle is a free joint. Keeping q synchronized also makes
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
