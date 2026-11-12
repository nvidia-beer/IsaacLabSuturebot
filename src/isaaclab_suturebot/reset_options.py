"""Shared initialization perturbation options for training and evaluation."""

import math


def reset_position_noise(stage, requested=None):
    """Resolve meters of position noise without changing the stage defaults."""
    if requested is None:
        return 0.0007 if stage == "approach" else 0.0
    if isinstance(requested, bool) or not math.isfinite(requested) or requested < 0:
        raise ValueError("Reset position noise must be finite and nonnegative, in meters")
    return float(requested)
