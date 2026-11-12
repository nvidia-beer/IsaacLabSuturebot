"""Shared teacher-state preprocessing for simulation and reference fitting."""

from __future__ import annotations

import numpy as np

from isaaclab_suturebot.curriculum import STATE_DIM

PREVIOUS_ACTION = slice(30, 36)


def teacher_states(states, *, action_history=True):
    """Preserve the 43D layout while optionally hiding the prior six actions.

    The input array is never modified. Apply this before observation
    normalization in both the physical environment and behavior cloning.
    """
    if type(action_history) is not bool:
        raise ValueError("teacher_action_history must be boolean")
    result = np.array(states, dtype=np.float32, copy=True)
    if result.ndim != 2 or result.shape[1] != STATE_DIM:
        raise ValueError("Teacher states must have shape [N,43]")
    if not action_history:
        result[:, PREVIOUS_ACTION] = 0
    return result
