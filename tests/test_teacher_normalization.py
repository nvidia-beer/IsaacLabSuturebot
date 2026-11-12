"""Actual CPU PPO updates exercise frozen observation buffers and trainable weights."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from isaaclab_suturebot.checkpoints import checkpoint_metadata
from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config
from isaaclab_suturebot.train import main, parser
from isaaclab_suturebot.training_options import (
    apply_teacher_normalization_options,
    resolve_teacher_normalization_freeze,
)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner():
    torch.manual_seed(512)
    state = torch.randn(4, 43)
    obs = TensorDict({"policy": state, "critic": state.clone()}, batch_size=[4])
    env = SimpleNamespace(get_observations=lambda: obs, cfg={}, num_envs=4, num_actions=6, device="cpu")
    cfg = StatePPORunnerCfg()
    cfg.device, cfg.num_steps_per_env = "cpu", 2
    cfg.algorithm.num_learning_epochs, cfg.algorithm.num_mini_batches = 2, 1
    cfg.algorithm.schedule = "fixed"
    return OnPolicyRunner(env, runner_config(cfg), log_dir=None, device="cpu"), obs


def calibrate(algorithm):
    for role in ("actor", "critic"):
        getattr(algorithm, role).obs_normalizer.update(torch.randn(64, 43))


def ppo_update(algorithm, obs):
    algorithm.train_mode()
    with torch.inference_mode():
        for step in range(2):
            current = obs.apply(lambda tensor, step=step: tensor + 0.2 * step)
            actions = algorithm.act(current)
            rewards = 0.1 - actions.square().sum(dim=1)
            algorithm.process_env_step(current, rewards, torch.zeros(4, dtype=torch.bool), {})
        algorithm.compute_returns(current)
    losses = algorithm.update()
    assert all(torch.isfinite(torch.tensor(value)).item() for value in losses.values())


def assert_buffers_equal(before, after):
    assert before.keys() == after.keys()
    for name in before:
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)


def test_fitted_actor_and_critic_normalizers_stay_exact_through_real_ppo_updates(tmp_path):
    source, obs = make_runner()
    calibrate(source.alg)
    path = tmp_path / "fitted.pt"
    torch.save({**source.alg.save(), "iter": 0, "infos": {}}, path)
    runner, _ = make_runner()
    runner.load(str(path), map_location="cpu")
    report = apply_teacher_normalization_options(runner.alg, requested=True, checkpoint_loaded=True)
    assert report["effective_observation_normalization_frozen"] is True
    assert report["observation_normalizers"]["actor"]["count_after_load"] == 64
    buffers = {
        role: copy.deepcopy(getattr(runner.alg, role).obs_normalizer.state_dict()) for role in ("actor", "critic")
    }
    weights = {role: copy.deepcopy(dict(getattr(runner.alg, role).named_parameters())) for role in ("actor", "critic")}
    for _ in range(3):
        ppo_update(runner.alg, obs)
        for role in ("actor", "critic"):
            model = getattr(runner.alg, role)
            assert model.training and model.obs_normalizer.training
            assert model.obs_normalizer.until == 64
            assert_buffers_equal(buffers[role], model.obs_normalizer.state_dict())
            assert all(parameter.requires_grad for parameter in model.parameters())
    assert runner.alg.optimizer.state
    for role in ("actor", "critic"):
        assert any(
            not torch.equal(weights[role][name], parameter)
            for name, parameter in getattr(runner.alg, role).named_parameters()
        )
    # The instance-local setting does not freeze another PPO algorithm.
    assert source.alg.actor.obs_normalizer.until is None
    ppo_update(source.alg, obs)
    assert int(source.alg.actor.obs_normalizer.count) == 72
    assert int(source.alg.critic.obs_normalizer.count) == 72


def test_checkpoint_metadata_restores_freeze_missing_from_rsl_state_dict(tmp_path):
    runner, obs = make_runner()
    calibrate(runner.alg)
    options = apply_teacher_normalization_options(runner.alg, requested=True, checkpoint_loaded=True)
    metadata = {"mode": "teacher", "stage": "exit", "teacher_optimization": options}
    path = tmp_path / "frozen.pt"
    torch.save({**runner.alg.save(), "iter": 4, "infos": metadata}, path)
    restored, _ = make_runner()
    restored.load(str(path), map_location="cpu")
    assert restored.alg.actor.obs_normalizer.until is None
    info = checkpoint_metadata(path)
    report = apply_teacher_normalization_options(restored.alg, checkpoint_metadata=info, checkpoint_loaded=True)
    assert report["requested_freeze_observation_normalization"] is None
    assert report["effective_observation_normalization_frozen"] is True
    ppo_update(restored.alg, obs)
    assert int(restored.alg.actor.obs_normalizer.count) == 64
    report = apply_teacher_normalization_options(
        restored.alg, requested=False, checkpoint_metadata=info, checkpoint_loaded=True
    )
    assert report["effective_observation_normalization_frozen"] is False
    ppo_update(restored.alg, obs)
    assert int(restored.alg.actor.obs_normalizer.count) == 72
    assert int(restored.alg.critic.obs_normalizer.count) == 72


def test_legacy_default_leaves_parameters_buffers_and_normalizer_settings_untouched():
    runner, obs = make_runner()
    calibrate(runner.alg)
    before = {role: copy.deepcopy(getattr(runner.alg, role).state_dict()) for role in ("actor", "critic")}
    report = apply_teacher_normalization_options(
        runner.alg, checkpoint_metadata={"mode": "teacher"}, checkpoint_loaded=True
    )
    assert report["effective_observation_normalization_frozen"] is False
    for role in ("actor", "critic"):
        assert_buffers_equal(before[role], getattr(runner.alg, role).state_dict())
        assert getattr(runner.alg, role).obs_normalizer.until is None
    ppo_update(runner.alg, obs)
    assert int(runner.alg.actor.obs_normalizer.count) == 72


@pytest.mark.parametrize(
    "broken", ["no_checkpoint", "uncalibrated_critic", "unsupported_critic", "nan_critic", "negative_variance"]
)
def test_freeze_requires_two_supported_fitted_finite_normalizers_and_is_atomic(broken):
    runner, _ = make_runner()
    calibrate(runner.alg)
    if broken == "uncalibrated_critic":
        runner.alg.critic.obs_normalizer.count.zero_()
    elif broken == "unsupported_critic":
        runner.alg.critic.obs_normalizer = torch.nn.Identity()
    elif broken == "nan_critic":
        runner.alg.critic.obs_normalizer._mean[0, 0] = float("nan")
    elif broken == "negative_variance":
        runner.alg.critic.obs_normalizer._var[0, 0] = -1
    with pytest.raises(ValueError, match="checkpoint|samples|unsupported|non-finite|variance"):
        apply_teacher_normalization_options(runner.alg, requested=True, checkpoint_loaded=broken != "no_checkpoint")
    assert runner.alg.actor.obs_normalizer.until is None


@pytest.mark.parametrize("bad", [1, "true", None])
def test_malformed_resume_metadata_fails_closed(bad):
    with pytest.raises(ValueError, match="must be a boolean"):
        resolve_teacher_normalization_freeze(
            None, {"teacher_optimization": {"effective_observation_normalization_frozen": bad}}
        )


@pytest.mark.parametrize("flag", ["--freeze-observation-normalization", "--no-freeze-observation-normalization"])
def test_explicit_normalization_flags_are_teacher_only(monkeypatch, flag):
    monkeypatch.setattr("sys.argv", ["train", "--mode", "student", flag])
    with pytest.raises(ValueError, match="require --mode teacher"):
        main()


def test_freeze_requires_checkpoint_before_gate_or_physics(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train", "--freeze-observation-normalization"])
    with pytest.raises(ValueError, match="requires --checkpoint"):
        main()
    assert parser().parse_args([]).freeze_observation_normalization is None
    assert resolve_teacher_normalization_freeze(None, None) is False
