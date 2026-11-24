"""Shared teacher-state preprocessing for simulation and reference fitting."""

from __future__ import annotations

import numpy as np

from isaaclab_suturebot.control import previous_action_slice, teacher_dimension

PREVIOUS_ACTION = slice(30, 36)


def teacher_states(states, *, action_history=True, control_mode="free_needle"):
    """Preserve the 43D layout while optionally hiding the prior six actions.

    The input array is never modified. Apply this before observation
    normalization in both the physical environment and behavior cloning.
    """
    if type(action_history) is not bool:
        raise ValueError("teacher_action_history must be boolean")
    result = np.array(states, dtype=np.float32, copy=True)
    if result.ndim != 2 or result.shape[1] != teacher_dimension(control_mode):
        raise ValueError(f"Teacher states must have shape [N,{teacher_dimension(control_mode)}]")
    if not action_history:
        result[:, previous_action_slice(control_mode)] = 0
    return result
