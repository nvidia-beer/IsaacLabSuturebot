"""Needle insertion with the dVRK tools: the state task, trained with RSL-RL PPO."""

import gymnasium as gym

_PACKAGE = "isaaclab_suturebot.tasks.needle_insertion.config.dvrk"

gym.register(
    id="SutureBot-Needle-Insertion-dVRK",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.env_cfg:DVRKNeedleInsertionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_PACKAGE}.agents.rsl_rl_ppo_cfg:DVRKNeedleInsertionPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
