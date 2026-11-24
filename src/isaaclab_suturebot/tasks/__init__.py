"""Discoverable Isaac Lab task registrations."""

import gymnasium as gym

for suffix, config in (
    ("State", "FreeNeedleEnvCfg"),
    ("Stereo", "FreeNeedleStereoEnvCfg"),
    ("Grasp-State", "SutureEnvCfg"),
    ("Grasp-Stereo", "SutureStereoEnvCfg"),
):
    gym.register(
        id=f"Isaac-SutureBot-{suffix}-v0",
        entry_point="isaaclab_suturebot.tasks.env:SutureEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"isaaclab_suturebot.tasks.env_cfg:{config}",
            "rsl_rl_cfg_entry_point": (
                "isaaclab_suturebot.tasks.agents:"
                + ("StatePPORunnerCfg" if suffix.endswith("State") else "StereoDistillationRunnerCfg")
            ),
            "default_agent": "rsl_rl",
        },
    )
