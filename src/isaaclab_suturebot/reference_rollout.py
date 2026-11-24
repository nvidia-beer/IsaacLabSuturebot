"""Optional frozen CPU state-policy rollouts with clean physical feedback labels."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from isaaclab_suturebot.checkpoints import teacher_action_history_contract, validate_checkpoint
from isaaclab_suturebot.curriculum import STATE_DIM
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.student_initialization import verify_checkpoint_unchanged

COMMAND_FORMULA = "clip(reference_fraction * clean_reference + (1-reference_fraction) * deterministic_actor_mean + Gaussian_noise, -1, 1)"


def validate_rollout_options(checkpoint, reference_fraction, *, reference, fit_only=False):
    """Require an intentional, completely specified collection-only blend."""
    if checkpoint is None and reference_fraction is None:
        return
    if fit_only:
        raise ValueError("Rollout checkpoint/fraction options require collection, not --fit-only")
    if checkpoint is None or reference_fraction is None:
        raise ValueError("Specify --rollout-checkpoint and --reference-fraction together")
    if reference != "feedback":
        raise ValueError("State-policy rollouts require --reference feedback")
    if (
        type(reference_fraction) not in (int, float)
        or not np.isfinite(reference_fraction)
        or not 0 <= reference_fraction <= 1
    ):
        raise ValueError("Reference fraction must be finite and lie in [0,1]")


def rollout_commands(labels, policy_means, *, reference_fraction, noise_std, rng):
    """Blend means before noise/final clipping; never modify feedback labels."""
    validate_rollout_options("validated-checkpoint", reference_fraction, reference="feedback")
    labels = np.asarray(labels, dtype=np.float32)
    policy_means = np.asarray(policy_means, dtype=np.float32)
    if (
        labels.ndim != 2
        or labels.shape[1] != 6
        or policy_means.shape != labels.shape
        or not np.isfinite(labels).all()
        or np.any(np.abs(labels) > 1)
        or not np.isfinite(policy_means).all()
    ):
        raise ValueError("Rollouts require bounded clean [N,6] labels and matching finite policy means")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Action noise standard deviation must be finite and nonnegative")
    commands = reference_fraction * labels + (1 - reference_fraction) * policy_means
    if noise_std:
        commands = commands + rng.normal(0, noise_std, commands.shape)
    return np.clip(commands, -1, 1).astype(np.float32)


def validate_rollout_provenance(mixture, metadata):
    """Check the additive schema-2 contract before accepting mixed executions."""
    if not isinstance(mixture, dict):
        raise ValueError("Rollout mixture provenance must be a dictionary")
    validate_rollout_options(
        mixture.get("checkpoint_path"), mixture.get("reference_fraction"), reference=metadata.get("reference")
    )
    digest = mixture.get("checkpoint_sha256")
    if (
        type(mixture.get("schema_version")) is not int
        or mixture["schema_version"] != 1
        or not isinstance(mixture.get("checkpoint_path"), str)
        or not mixture["checkpoint_path"]
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or mixture.get("checkpoint_mode") != "teacher"
        or mixture.get("checkpoint_stage") != metadata.get("stage")
        or mixture.get("solver_fingerprint") != metadata.get("solver_fingerprint")
        or type(mixture.get("teacher_action_history")) is not bool
        or mixture.get("observation_groups") != ["policy"]
        or mixture.get("inference_device") != "cpu"
        or mixture.get("deterministic") is not True
        or mixture.get("command_formula") != COMMAND_FORMULA
        or mixture.get("label_semantics") != "clean_feedback_reference_at_observed_physical_state"
    ):
        raise ValueError("Rollout mixture lacks the validated teacher/hash/mask/command contract")


class FrozenStateRollout:
    """Load only the validated feed-forward actor; preserve its loaded statistics."""

    def __init__(self, checkpoint, *, stage, evidence, reference_fraction):
        import torch
        from rsl_rl.models import MLPModel
        from rsl_rl.utils import resolve_class
        from tensordict import TensorDict

        validate_rollout_options(checkpoint, reference_fraction, reference="feedback")
        metadata = validate_checkpoint(
            checkpoint,
            stage=stage,
            controller="teacher",
            solver_fingerprint=evidence["solver_fingerprint"],
            runtime_identity=evidence["runtime_identity"],
            control_mode="free_needle",
        )
        configuration = metadata.get("runner_configuration")
        groups = configuration.get("obs_groups") if isinstance(configuration, dict) else None
        if not isinstance(groups, dict) or groups.get("actor") != ["policy"]:
            raise ValueError("Rollout teacher must consume only the recorded 43D policy observation group")
        actor_configuration = configuration.get("actor")
        if not isinstance(actor_configuration, dict):
            raise ValueError("Rollout teacher lacks its actor architecture")
        model_class, kwargs = resolve_class(deepcopy(actor_configuration))
        if model_class is not MLPModel:
            raise ValueError("Rollout collection supports only the configured feed-forward MLP state teacher")
        self.action_history = teacher_action_history_contract(metadata)
        observations = TensorDict({"policy": torch.zeros(1, STATE_DIM)}, batch_size=[1], device="cpu")
        # Construction may initialize weights, but it must not consume the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            self.actor = model_class(observations, configuration["obs_groups"], "actor", 6, **kwargs).cpu()
        verify_checkpoint_unchanged(checkpoint, metadata)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(payload["actor_state_dict"], strict=True)
        verify_checkpoint_unchanged(checkpoint, metadata)
        self.actor.eval().requires_grad_(False)
        if any(not torch.isfinite(value).all() for value in self.actor.state_dict().values()):
            raise ValueError("Rollout checkpoint actor or normalizer contains nonfinite values")
        self.checkpoint = Path(checkpoint)
        self.checkpoint_metadata = metadata
        self.metadata = {
            "schema_version": 1,
            "checkpoint_path": str(self.checkpoint.resolve()),
            "checkpoint_sha256": metadata["validated_checkpoint_sha256"],
            "checkpoint_mode": metadata["mode"],
            "checkpoint_stage": metadata["stage"],
            "solver_fingerprint": metadata["solver_fingerprint"],
            "teacher_action_history": self.action_history,
            "observation_groups": ["policy"],
            "inference_device": "cpu",
            "deterministic": True,
            "reference_fraction": float(reference_fraction),
            "command_formula": COMMAND_FORMULA,
            "label_semantics": "clean_feedback_reference_at_observed_physical_state",
            "physical_transitions": "actual observed states and executed commands; no pose edits or synthetic transitions",
        }

    def __call__(self, states):
        import torch
        from tensordict import TensorDict

        values = teacher_states(states, action_history=self.action_history)
        if not np.isfinite(values).all():
            raise ValueError("Rollout policy received nonfinite physical state features")
        observations = TensorDict({"policy": torch.from_numpy(values)}, batch_size=[len(values)], device="cpu")
        with torch.inference_mode():
            means = self.actor(observations, stochastic_output=False).numpy().copy()
        if means.shape != (len(values), 6) or not np.isfinite(means).all():
            raise ValueError("Rollout policy produced invalid deterministic action means")
        return means

    def verify_unchanged(self):
        verify_checkpoint_unchanged(self.checkpoint, self.checkpoint_metadata)
