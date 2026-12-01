"""Isaac Lab's Newton manager for the suture worlds: one ``SolverSuture`` steps the world of every environment.

The task's prestartup event gives the manager the scene of one world and the place of each environment's world
(:meth:`NewtonSutureManager.add_worlds`). When Isaac Lab finalizes its Newton model, the manager puts a world of that
scene at each place and then builds the solver from the finished model, whose state becomes Isaac Lab's. The solver
finds its own contacts and steps a frame from its target arrays, which the task's action writes. Its frame runs on the
host between kernels, so it is not captured in a CUDA graph. The worlds that the task's reset event marks in Isaac
Lab's reset mask are put back to their start by the solver.
"""

from __future__ import annotations

import newton
import warp as wp

from isaaclab_newton.physics import NewtonManager


def _keep_newton_image_panel() -> None:
    """Let Newton's viewer draw its own image panel.

    Isaac Lab 3.0.0's Newton viewer replaces the panel's ``draw`` with one of Newton 1.6's signature; the solver needs
    Newton 1.8, which calls it with more arguments, so that viewer would fail on every frame.
    """
    from isaaclab_visualizers.newton.newton_visualizer import _NewtonViewerUIMixin

    _NewtonViewerUIMixin._patch_image_logger = lambda self: None


_keep_newton_image_panel()


class NewtonSutureManager(NewtonManager):
    """Newton manager whose solver is the ``SolverSuture`` of every environment's suture world."""

    # Set by add_worlds: the scene's config, its world and solver settings and, until the model holds the worlds, a
    # builder of one world and the place of each environment's world [m].
    config = world = settings = builder = places = None
    # The solver of every world, how many frames it has stepped and how many times worlds were put back.
    solver = None
    frames = resets = 0

    @classmethod
    def add_worlds(cls, config, places) -> None:
        """Make the scene of ``config`` once; the model will hold one world of it at each of ``places`` [m]."""
        from newton_solver_suturebot import add_suture_world, suture_world

        from isaaclab_suturebot.display import add_display

        world, NewtonSutureManager.settings = suture_world(config)
        NewtonSutureManager.builder = newton.ModelBuilder()
        NewtonSutureManager.world = add_suture_world(NewtonSutureManager.builder, world)
        add_display(NewtonSutureManager.builder, NewtonSutureManager.world)
        NewtonSutureManager.config, NewtonSutureManager.places = config, places

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: newton.ModelBuilder) -> None:
        if cls.world is None:
            raise RuntimeError("No suture world was added: the task's prestartup event adds it")
        if builder.world_count or builder.body_count or builder.particle_count:
            raise RuntimeError("The suture worlds are the whole model: the Isaac Lab scene must have no assets")
        # Each world's labels under its environment's prim path: the visualizers map bodies by labels unique to a world.
        for index, place in enumerate(cls.places):
            builder.begin_world()
            builder.add_builder(
                cls.builder,
                xform=wp.transform(tuple(map(float, place)), wp.quat_identity()),
                label_prefix=f"/World/envs/env_{index}",
            )
            builder.end_world()
        # The model has the worlds now; where each stands is the solver's ``origins``.
        NewtonSutureManager.builder = NewtonSutureManager.places = None
        # Isaac Lab's backend reads the deformable groups of Newton 1.6; Newton 1.8 has none.
        for family in ("cloth", "soft"):
            for field in ("label", "particle_start", "particle_end"):
                if not hasattr(builder, f"_{family}_{field}"):
                    setattr(builder, f"_{family}_{field}", [])

    @classmethod
    def _build_solver(cls, model: newton.Model, solver_cfg) -> None:
        from newton_solver_suturebot import SolverSuture

        if cls._solver_dt != cls.settings.frame_dt:
            raise ValueError(f"A physics step must be one frame of the suture solver, {cls.settings.frame_dt} s")
        NewtonSutureManager.solver = SolverSuture(model, cls.world, cls.settings)
        # Isaac Lab's state is the solver's own, as in the solver's examples: a frame copies no state in or out.
        cls.backend.state_0 = NewtonSutureManager.solver.state
        NewtonSutureManager.frames = 0
        NewtonManager._solver = NewtonSutureManager.solver
        NewtonManager._use_single_state = True
        NewtonManager._needs_collision_pipeline = False
        NewtonManager._supports_rigid_body_force_input = False

    @classmethod
    def _run_solver_substeps(cls, contacts) -> None:
        """One frame of every world, without Isaac Lab's force staging and clearing.

        The solver's frame writes ``body_f`` and ``particle_f`` of the state itself; nothing applies outside forces.
        """
        state = cls.backend.state_0
        NewtonSutureManager.solver.step(state, state, None, None, cls._solver_dt)
        NewtonSutureManager.frames += 1

    @classmethod
    def _reset_solver_internals(cls, world_mask) -> None:
        """Put the worlds of Isaac Lab's reset mask back to their start: ``invalidate_body_state`` marks them on the
        device and ``forward`` or the next step calls this."""
        NewtonSutureManager.solver.reset(cls.backend.state_0, world_mask)
        NewtonSutureManager.resets += 1

    @classmethod
    def _eval_fk_impl(cls, world_reset_mask, fk_mask) -> None:
        """Nothing: the solver's poses are its own, and kinematics from the joints would move its tools."""

    @classmethod
    def _supports_cuda_graph_capture(cls) -> bool:
        """No: the solver's frame runs on the host between kernels, so Isaac Lab steps it without a graph."""
        return False

    @classmethod
    def _solver_specific_clear(cls) -> None:
        solver = NewtonSutureManager.solver
        NewtonSutureManager.solver = NewtonSutureManager.config = NewtonSutureManager.world = None
        NewtonSutureManager.settings = NewtonSutureManager.builder = NewtonSutureManager.places = None
        NewtonSutureManager.frames = NewtonSutureManager.resets = 0
        if solver is not None:
            solver.close()
