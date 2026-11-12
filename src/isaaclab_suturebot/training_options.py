"""Explicit teacher optimizer options applied after checkpoint restoration."""

from __future__ import annotations

import math


def validate_optimizer_reset(mode, *, requested=False, checkpoint=None):
    """An optimizer restart is explicit teacher initialization, never inherited."""
    if not isinstance(requested, bool):
        raise ValueError("Reset optimizer must be a boolean")
    if requested and mode != "teacher":
        raise ValueError("--reset-optimizer requires --mode teacher")
    if requested and checkpoint is None:
        raise ValueError("--reset-optimizer requires --checkpoint")


def apply_teacher_optimizer_reset(algorithm, *, requested=False):
    """Clear only loaded per-parameter optimizer state before explicit overrides.

    Retain the optimizer object, parameter groups and their settings. PyTorch
    lazily creates fresh Adam moments and step counters on the next update.
    Model parameters/buffers, distribution and runner iteration are untouched.
    """
    if not isinstance(requested, bool):
        raise ValueError("Reset optimizer must be a boolean")
    state = algorithm.optimizer.state
    count = len(state)
    if requested:
        state.clear()
    return {
        "requested_reset_optimizer": requested,
        "effective_optimizer_reset": requested,
        "cleared_optimizer_state_entries": count if requested else 0,
        "optimizer_state_entries_after_reset": len(state),
        "optimizer_reset_scope": "per-parameter state only; groups, model tensors and iteration preserved",
    }


def validate_action_std(value):
    """Match RSL's numerical floor and this task's explicit exploration ceiling."""
    if value is not None and (isinstance(value, bool) or not math.isfinite(value) or not 1e-6 <= value <= 0.3):
        raise ValueError("Action standard deviation must be finite and within [1e-6, 0.3]")


def exploration_checkpoint_metadata(mode, primary=None, initial_student=None):
    """A distillation teacher must never configure its student's exploration."""
    candidate = initial_student if mode == "student" and initial_student is not None else primary
    return candidate if candidate is not None and candidate.get("mode") == mode else None


def _gaussian_distribution(model):
    from rsl_rl.modules import GaussianDistribution

    distribution = getattr(model, "distribution", None)
    if not isinstance(distribution, GaussianDistribution) or distribution.std_type != "log":
        raise ValueError("Action standard deviation override requires RSL's log Gaussian distribution")
    return distribution


def _set_std_range(distribution, limits):
    if (
        not isinstance(limits, (list, tuple))
        or len(limits) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in limits)
        or not 1e-6 <= limits[0] <= limits[1]
    ):
        raise ValueError("Checkpoint exploration standard-deviation limits are invalid")
    distribution.std_range = [float(v) for v in limits]
    # RSL log Gaussians use this cached logarithmic range, not std_range.
    distribution.log_std_range = [math.log(v) for v in limits]


def apply_action_std_override(model, value):
    """Set only Gaussian exploration after loading; retain mean weights and Adam state."""
    import torch

    validate_action_std(value)
    if value is None:
        return
    distribution = _gaussian_distribution(model)
    lower, upper = distribution.std_range
    _set_std_range(distribution, [min(lower, value), max(upper, value)])
    with torch.no_grad():
        distribution.log_std_param.fill_(math.log(value))
    # Every subsequent stochastic model forward refreshes the distribution.
    # Also refresh an existing cached distribution for direct sample() callers.
    if distribution._distribution is not None:
        distribution.update(distribution.mean.detach())


def apply_exploration_options(model, *, value=None, checkpoint_metadata=None):
    """Restore plain-Python clamp limits, then apply an optional fresh std value."""
    validate_action_std(value)
    inherited = (checkpoint_metadata or {}).get("exploration", {})
    if not isinstance(inherited, dict):
        raise ValueError("Checkpoint exploration metadata must be an object")
    limits = inherited.get("effective_std_range_after_load")
    distribution = _gaussian_distribution(model)
    if limits is not None:
        _set_std_range(distribution, limits)
    apply_action_std_override(model, value)
    actual = distribution.log_std_param.detach().clamp(*distribution.log_std_range).exp()
    return {
        "requested_action_std": value,
        "effective_action_std_after_load": actual.cpu().tolist(),
        "effective_std_range_after_load": list(distribution.std_range),
        "effective_log_std_range_after_load": list(distribution.log_std_range),
        "inherited_limits_checkpoint_sha256": (checkpoint_metadata or {}).get("validated_checkpoint_sha256")
        if limits is not None
        else None,
        "scope": "stochastic training actions only; deterministic policy means unchanged by this setting",
    }


def validate_teacher_optimization_options(
    mode, *, learning_rate=None, learning_rate_schedule=None, freeze_observation_normalization=None
):
    if mode != "teacher" and any(
        option is not None for option in (learning_rate, learning_rate_schedule, freeze_observation_normalization)
    ):
        raise ValueError("Teacher optimization overrides require --mode teacher")
    if learning_rate is not None and (
        isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0
    ):
        raise ValueError("Learning rate must be positive and finite")
    if learning_rate_schedule not in (None, "fixed", "adaptive"):
        raise ValueError("Learning-rate schedule must be fixed or adaptive")
    if freeze_observation_normalization is not None and not isinstance(freeze_observation_normalization, bool):
        raise ValueError("Freeze observation normalization must be a boolean or None")


def resolve_teacher_normalization_freeze(requested, checkpoint_metadata=None):
    """Explicit flags win; older checkpoints retain ordinary running statistics."""
    validate_teacher_optimization_options("teacher", freeze_observation_normalization=requested)
    if requested is not None:
        return requested
    options = (checkpoint_metadata or {}).get("teacher_optimization", {})
    if not isinstance(options, dict):
        raise ValueError("Checkpoint teacher_optimization metadata must be an object")
    inherited = options.get("effective_observation_normalization_frozen", False)
    if not isinstance(inherited, bool):
        raise ValueError("Checkpoint normalization freeze metadata must be a boolean")
    return inherited


def apply_teacher_normalization_options(
    algorithm, *, requested=None, checkpoint_metadata=None, checkpoint_loaded=False
):
    """Use RSL's per-instance sample limit without disabling gradients or train mode.

    RSL 5.5.1 updates these statistics after PPO's gradient/KL updates. Its
    ``until`` attribute is not in state_dict, so this setting must be restored
    from our checkpoint metadata after loading the fitted buffers.
    """
    from rsl_rl.modules.normalization import EmpiricalNormalization

    frozen = resolve_teacher_normalization_freeze(requested, checkpoint_metadata)
    normalizers = {role: getattr(getattr(algorithm, role), "obs_normalizer", None) for role in ("actor", "critic")}
    if frozen:
        if not checkpoint_loaded:
            raise ValueError("Freezing observation normalization requires a loaded checkpoint with fitted statistics")
        # Validate both before changing either, including the untrained-critic case.
        for role, normalizer in normalizers.items():
            if not isinstance(normalizer, EmpiricalNormalization):
                raise ValueError(f"Cannot freeze unsupported {role} observation normalizer")
            if normalizer.count.ndim != 0 or int(normalizer.count.item()) <= 0:
                raise ValueError(f"Cannot freeze {role} observation normalization without fitted samples")
            if any(not value.isfinite().all().item() for value in (normalizer._mean, normalizer._var, normalizer._std)):
                raise ValueError(f"Cannot freeze non-finite {role} observation normalization")
            if (normalizer._var < 0).any().item() or (normalizer._std < 0).any().item():
                raise ValueError(f"Cannot freeze invalid {role} observation normalization variance")
        for normalizer in normalizers.values():
            normalizer.until = int(normalizer.count.item())
    elif requested is False:
        # Explicit unfreeze also works on an already configured instance.
        for normalizer in normalizers.values():
            if isinstance(normalizer, EmpiricalNormalization):
                normalizer.until = None
    report = {}
    for role, normalizer in normalizers.items():
        report[role] = {
            "type": f"{type(normalizer).__module__}.{type(normalizer).__qualname__}",
            "count_after_load": int(normalizer.count.item())
            if isinstance(normalizer, EmpiricalNormalization)
            else None,
            "until_after_load": normalizer.until if isinstance(normalizer, EmpiricalNormalization) else None,
        }
    return {
        "requested_freeze_observation_normalization": requested,
        "effective_observation_normalization_frozen": frozen,
        "observation_normalizers": report,
    }


def configure_teacher_optimization(run_cfg, *, learning_rate=None, learning_rate_schedule=None):
    """Set requested construction settings; omitted options preserve defaults."""
    validate_teacher_optimization_options(
        "teacher", learning_rate=learning_rate, learning_rate_schedule=learning_rate_schedule
    )
    if learning_rate is not None:
        run_cfg.algorithm.learning_rate = float(learning_rate)
    if learning_rate_schedule is not None:
        run_cfg.algorithm.schedule = learning_rate_schedule


def apply_teacher_optimization_overrides(algorithm, *, learning_rate=None, learning_rate_schedule=None):
    """Reapply explicit options after PPO.load restores Adam's saved learning rate."""
    validate_teacher_optimization_options(
        "teacher", learning_rate=learning_rate, learning_rate_schedule=learning_rate_schedule
    )
    if learning_rate is not None:
        algorithm.learning_rate = float(learning_rate)
        for group in algorithm.optimizer.param_groups:
            group["lr"] = float(learning_rate)
    if learning_rate_schedule is not None:
        algorithm.schedule = learning_rate_schedule
    distribution = getattr(algorithm.actor, "distribution", None)
    log_std = getattr(distribution, "log_std_param", None)
    action_std = None
    if log_std is not None:
        std = log_std.detach().exp()
        limits = getattr(distribution, "std_range", None)
        if limits is not None:
            std = std.clamp(min=limits[0], max=limits[1])
        action_std = std.cpu().tolist()
    return {
        "requested_learning_rate": learning_rate,
        "requested_learning_rate_schedule": learning_rate_schedule,
        "effective_optimizer_learning_rates_after_load": [
            float(group["lr"]) for group in algorithm.optimizer.param_groups
        ],
        "effective_algorithm_learning_rate_after_load": float(algorithm.learning_rate),
        "effective_learning_rate_schedule_after_load": algorithm.schedule,
        "effective_action_std_after_load": action_std,
    }
