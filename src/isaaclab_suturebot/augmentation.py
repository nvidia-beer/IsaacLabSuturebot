"""Synthetic actor observations for feedback-reference imitation on CPU.

These transforms do not create physical transitions or alter critic targets.
The feedback expert uses measured/commanded pose and is invariant to velocity.
"""

from __future__ import annotations

import math
from numbers import Real

VELOCITY_COLUMNS = slice(7, 13)


def validate_velocity_dropout(probability, provenance=None):
    """Validate a probability and, when supplied, its demonstration provenance.

    Fitting must pass provenance. The observation helper calls this without
    provenance only to check its numerical argument; it cannot inspect datasets.
    """
    if (
        not isinstance(probability, Real)
        or isinstance(probability, bool)
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Velocity dropout probability must be finite and lie in [0,1]")
    probability = float(probability)
    if (
        probability
        and provenance is not None
        and (
            not isinstance(provenance, dict)
            or provenance.get("schema_version") != 2
            or provenance.get("reference") != "feedback"
        )
    ):
        raise ValueError("Actor velocity dropout requires a schema 2 feedback-reference dataset")
    return probability


def actor_velocity_dropout(observations, probability, *, generator=None):
    """Zero all six velocity columns in independently sampled actor rows.

    Input is the already-preprocessed raw teacher observation, before empirical
    normalization. Only the ``policy`` tensor is replaced. The ``critic`` group,
    any other group, and the original policy tensor keep their exact values even
    when they share storage. The caller must still evaluate the critic on its
    original physical observations and returns.
    """
    probability = validate_velocity_dropout(probability)
    if probability == 0:
        return observations
    import torch

    policy = observations["policy"]
    if not isinstance(policy, torch.Tensor) or policy.ndim != 2 or policy.shape[1] != 43:
        raise ValueError("Actor velocity dropout requires a [batch,43] policy tensor")
    selected = torch.rand(policy.shape[0], device=policy.device, generator=generator) < probability
    result = observations.clone(recurse=False)
    result["policy"] = policy.clone()
    result["policy"][selected, VELOCITY_COLUMNS] = 0
    return result
