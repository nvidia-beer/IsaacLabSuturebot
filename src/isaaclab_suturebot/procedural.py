"""Use the solver's shared physical-grasp procedure in the integration viewer."""

from newton_solver_suturebot.examples._grasp_procedure import (
    ProceduralGraspController,
    gripper_target,
)

__all__ = ["ProceduralGraspController", "gripper_target"]
