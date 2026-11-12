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
    """Teacher labels match the bounded actions actually executed by the servo."""

    def act(self, obs):
        actions = super().act(obs)
        self.transition.privileged_actions = self.transition.privileged_actions.clamp(-1, 1)
        return actions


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
