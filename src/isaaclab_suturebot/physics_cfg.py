"""Configuration of the suture worlds' physics, safe to load before the runtime starts (no Newton or OpenUSD)."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonSolverCfg

FRAME_DT = 1.0 / 60.0
"""Length of a frame of the suture solver [s]: one physics step and one control step of the task."""


@configclass
class SutureSolverCfg(NewtonSolverCfg):
    """Selects :class:`isaaclab_suturebot.physics.NewtonSutureManager` as the Newton manager."""

    class_type: type | str = "{DIR}.physics:NewtonSutureManager"
