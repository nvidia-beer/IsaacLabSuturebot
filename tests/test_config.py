"""Configuration contracts of the needle-insertion task."""

import gymnasium as gym

import isaaclab_suturebot.tasks  # noqa: F401  (registers the tasks)
from isaaclab_suturebot.physics_cfg import FRAME_DT
from isaaclab_suturebot.tasks.needle_insertion.config.dvrk.agents.rsl_rl_ppo_cfg import (
    DVRKNeedleInsertionPPORunnerCfg,
)
from isaaclab_suturebot.tasks.needle_insertion.config.dvrk.env_cfg import DVRKNeedleInsertionEnvCfg


def test_task_is_registered_with_rsl_rl_entry_points():
    ids = sorted(task for task in gym.registry if task.startswith("SutureBot-"))
    assert ids == ["SutureBot-Needle-Insertion-dVRK"]
    kwargs = gym.spec(ids[0]).kwargs
    assert kwargs["env_cfg_entry_point"].endswith("env_cfg:DVRKNeedleInsertionEnvCfg")
    assert kwargs["rsl_rl_cfg_entry_point"].endswith("rsl_rl_ppo_cfg:DVRKNeedleInsertionPPORunnerCfg")


def test_the_policy_acts_at_15_hz_on_frames_of_the_suture_solver():
    cfg = DVRKNeedleInsertionEnvCfg()
    assert cfg.sim.dt == FRAME_DT
    assert cfg.decimation * cfg.sim.dt == 1.0 / 15.0
    assert cfg.sim.physics.num_substeps == 1
    assert not cfg.sim.physics.use_cuda_graph
    assert str(cfg.sim.physics.solver_cfg.class_type) == "isaaclab_suturebot.physics:NewtonSutureManager"
    assert cfg.episode_length_s == 15.0


def test_the_scene_has_no_assets_and_is_not_replicated():
    cfg = DVRKNeedleInsertionEnvCfg()
    assert not cfg.scene.replicate_physics, "the prestartup event that adds the suture worlds needs it off"
    assert cfg.events.suture_worlds.mode == "prestartup"
    assert cfg.events.start_stitch.mode == "reset"
    assert cfg.scene.num_envs == 16


def test_training_widens_the_stitches_and_play_draws_from_the_full_spread():
    cfg = DVRKNeedleInsertionEnvCfg()
    assert cfg.curriculum.stitch_spread.params["start"] == 0.0
    cfg.play_mode()
    assert cfg.curriculum.stitch_spread.params["start"] == 1.0
    assert cfg.scene.num_envs == 4


def test_the_critic_is_privileged():
    cfg = DVRKNeedleInsertionEnvCfg()
    policy, critic = set(vars(cfg.observations.policy)), set(vars(cfg.observations.critic))
    assert policy < critic
    assert critic - policy == {"jaw_forces", "target_limited"}
    agent = DVRKNeedleInsertionPPORunnerCfg()
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert agent.clip_actions == 1.0
