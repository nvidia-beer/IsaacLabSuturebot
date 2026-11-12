"""PPO state teacher and on-policy stereo student, following the NVIDIA tutorial."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from rsl_rl.algorithms import Distillation


def runner_config(cfg):
    """Apply Isaac Lab's version adapter before passing configs to RSL-RL."""
    from importlib.metadata import version

    from isaaclab.utils import to_dict
    from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg

    return to_dict(handle_deprecated_rsl_rl_cfg(cfg.copy(), version("rsl-rl-lib")))


def teacher_model():
    return RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2, std_type="log", std_range=(0.05, 0.3)),
    )


@configclass
class StatePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 32
    max_iterations = 1000
    save_interval = 25
    experiment_name = "suturebot_state"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    clip_actions = 1.0
    init_at_random_ep_len = False
    actor = teacher_model()
    critic = RslRlMLPModelCfg(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=4,
        num_mini_batches=4,
        learning_rate=3e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


class BoundedTeacherDistillation(Distillation):
    """Bounded labels, with optional training-only teacher action guidance."""

    guidance_warmup_updates = 0
    guidance_decay_updates = 0

    def configure_guidance(self, warmup_updates=0, decay_updates=0):
        """Start a fresh action-guidance schedule; zero/zero is ordinary distillation."""
        for value in (warmup_updates, decay_updates):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Teacher guidance update counts must be nonnegative integers")
        if warmup_updates and not decay_updates:
            raise ValueError("Teacher guidance requires a positive decay count")
        self.guidance_warmup_updates = warmup_updates
        self.guidance_decay_updates = decay_updates
        self.num_updates = 0

    @property
    def teacher_fraction(self):
        if not self.guidance_decay_updates:
            return 0.0
        elapsed = max(0, self.num_updates - self.guidance_warmup_updates)
        return max(0.0, 1.0 - elapsed / self.guidance_decay_updates)

    def guidance_metadata(self):
        return {
            "schema_version": 1,
            "warmup_updates": self.guidance_warmup_updates,
            "decay_updates": self.guidance_decay_updates,
            "completed_updates": self.num_updates,
            "teacher_fraction": self.teacher_fraction,
            "scope": "training actions only; student inference receives no teacher action or state",
        }

    def act(self, obs):
        actions = super().act(obs)
        self.transition.privileged_actions = self.transition.privileged_actions.clamp(-1, 1)
        fraction = self.teacher_fraction
        if fraction:
            # Blend bounded servo increments, not poses. The normal environment
            # still executes the resulting action through the physical solver.
            actions = (1 - fraction) * actions.clamp(-1, 1) + fraction * self.transition.privileged_actions
            self.transition.actions = actions.detach()
        return actions

    def update(self):
        fraction = self.teacher_fraction
        losses = super().update()
        if self.guidance_decay_updates:
            losses["teacher_fraction"] = fraction
        return losses

    def save(self):
        payload = super().save()
        payload["teacher_guidance"] = self.guidance_metadata()
        return payload

    def load(self, loaded_dict, load_cfg, strict):
        resume_iteration = super().load(loaded_dict, load_cfg, strict)
        guidance = loaded_dict.get("teacher_guidance")
        if resume_iteration and guidance is not None:
            if guidance.get("schema_version") != 1:
                raise ValueError("Unsupported teacher guidance checkpoint schema")
            self.configure_guidance(guidance["warmup_updates"], guidance["decay_updates"])
            count = guidance["completed_updates"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("Invalid teacher guidance checkpoint update count")
            self.num_updates = count
        return resume_iteration


@configclass
class StereoDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    seed = 42
    num_steps_per_env = 32
    max_iterations = 1000
    save_interval = 25
    experiment_name = "suturebot_stereo"
    obs_groups = {"student": ["stereo_rgb"], "teacher": ["teacher_state"]}
    clip_actions = 1.0
    init_at_random_ep_len = False
    student = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2], activation="elu"
        ),
        hidden_dims=[256, 128],
        activation="elu",
        # RSL-RL's normalizer updates only 1D groups. Pure image input has
        # none; enabling it would concatenate an empty list after a rollout.
        obs_normalization=False,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.05, std_type="log"),
    )
    teacher = teacher_model()
    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="isaaclab_suturebot.tasks.agents:BoundedTeacherDistillation",
        num_learning_epochs=4,
        learning_rate=5e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        loss_type="mse",
    )


def student_config(inputs="stereo"):
    """Choose image-only input or the explicit image-plus-command comparison."""
    if inputs not in ("stereo", "stereo-command"):
        raise ValueError("Student inputs must be stereo or stereo-command")
    cfg = StereoDistillationRunnerCfg()
    if inputs == "stereo-command":
        cfg.obs_groups["student"] = ["stereo_rgb", "proprioception"]
        cfg.student.obs_normalization = True
    return cfg
