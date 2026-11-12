"""CPU checkpoint tests for teacher-only optimizer overrides."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config
from isaaclab_suturebot.train import main, parser
from isaaclab_suturebot.training_options import (
    apply_teacher_optimization_overrides,
    configure_teacher_optimization,
    validate_teacher_optimization_options,
)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def assert_tree_identical(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_identical(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_tree_identical(a, b)
    else:
        assert left == right


def make_runner(cfg):
    torch.manual_seed(51)
    state = torch.randn(2, 43)
    obs = TensorDict({"policy": state, "critic": state}, batch_size=[2])
    env = SimpleNamespace(get_observations=lambda: obs, cfg={}, num_envs=2, num_actions=6, device="cpu")
    cfg.device, cfg.num_steps_per_env = "cpu", 1
    return OnPolicyRunner(env, runner_config(cfg), log_dir=None, device="cpu"), obs


def test_explicit_rate_survives_actual_ppo_adam_checkpoint_restore(tmp_path):
    original_cfg = StatePPORunnerCfg()
    original_cfg.algorithm.learning_rate = 2e-4
    original_cfg.actor.distribution_cfg.init_std = 0.05
    original, obs = make_runner(original_cfg)
    original.alg.optimizer.zero_grad()
    (original.alg.actor(obs).square().mean() + original.alg.critic(obs).square().mean()).backward()
    original.alg.optimizer.step()
    assert original.alg.optimizer.state
    path = tmp_path / "teacher.pt"
    torch.save({**original.alg.save(), "iter": 17, "infos": {}}, path)

    new_cfg = StatePPORunnerCfg()
    configure_teacher_optimization(new_cfg, learning_rate=3e-5, learning_rate_schedule="fixed")
    restored, _ = make_runner(new_cfg)
    assert restored.alg.learning_rate == 3e-5
    restored.load(str(path), map_location="cpu")
    assert restored.alg.learning_rate == 2e-4
    assert all(group["lr"] == 2e-4 for group in restored.alg.optimizer.param_groups)
    before = copy.deepcopy(restored.alg.save())
    report = apply_teacher_optimization_overrides(restored.alg, learning_rate=3e-5, learning_rate_schedule="fixed")
    assert restored.alg.learning_rate == 3e-5
    assert restored.alg.schedule == "fixed"
    assert all(group["lr"] == 3e-5 for group in restored.alg.optimizer.param_groups)
    assert restored.current_learning_iteration == 17
    after = restored.alg.save()
    for group in before["optimizer_state_dict"]["param_groups"]:
        group["lr"] = 3e-5
    assert_tree_identical(before, after)
    assert report["requested_learning_rate"] == 3e-5
    assert report["effective_optimizer_learning_rates_after_load"] == [3e-5]
    assert report["effective_learning_rate_schedule_after_load"] == "fixed"
    assert report["effective_action_std_after_load"] == pytest.approx([0.05] * 6)


def test_omitted_options_leave_actual_models_optimizer_and_schedule_bit_identical(tmp_path):
    cfg = StatePPORunnerCfg()
    config_before = runner_config(cfg)
    configure_teacher_optimization(cfg)
    assert runner_config(cfg) == config_before
    runner, obs = make_runner(cfg)
    runner.alg.optimizer.zero_grad()
    (runner.alg.actor(obs).square().mean() + runner.alg.critic(obs).square().mean()).backward()
    runner.alg.optimizer.step()
    path = tmp_path / "teacher.pt"
    torch.save({**runner.alg.save(), "iter": 11, "infos": {}}, path)
    runner.load(str(path), map_location="cpu")
    before = copy.deepcopy(runner.alg.save())
    rate, schedule = runner.alg.learning_rate, runner.alg.schedule
    report = apply_teacher_optimization_overrides(runner.alg)
    assert_tree_identical(before, runner.alg.save())
    assert (runner.alg.learning_rate, runner.alg.schedule, runner.current_learning_iteration) == (rate, schedule, 11)
    assert report["requested_learning_rate"] is None
    assert report["requested_learning_rate_schedule"] is None


def test_explicit_rate_updates_every_optimizer_group_and_schedule_only_keeps_rates():
    algorithm = SimpleNamespace(
        actor=SimpleNamespace(distribution=None),
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.01}, {"lr": 0.02}]),
        learning_rate=0.01,
        schedule="adaptive",
    )
    report = apply_teacher_optimization_overrides(algorithm, learning_rate_schedule="fixed")
    assert report["effective_optimizer_learning_rates_after_load"] == [0.01, 0.02]
    assert algorithm.schedule == "fixed"
    report = apply_teacher_optimization_overrides(algorithm, learning_rate=3e-5)
    assert report["effective_optimizer_learning_rates_after_load"] == [3e-5, 3e-5]
    assert algorithm.learning_rate == 3e-5
    assert algorithm.schedule == "fixed"


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), True])
def test_rate_must_be_positive_finite(rate):
    with pytest.raises(ValueError, match="positive and finite"):
        validate_teacher_optimization_options("teacher", learning_rate=rate)


@pytest.mark.parametrize("arguments", [["--learning-rate", "3e-5"], ["--learning-rate-schedule", "fixed"]])
def test_student_options_rejected_before_checkpoint_or_gate(monkeypatch, arguments):
    monkeypatch.setattr("sys.argv", ["train", "--mode", "student", *arguments])
    with pytest.raises(ValueError, match="require --mode teacher"):
        main()


def test_options_default_to_none_and_unknown_schedule_is_rejected():
    args = parser().parse_args([])
    assert args.learning_rate is None and args.learning_rate_schedule is None
    validate_teacher_optimization_options("student")
    with pytest.raises(ValueError, match="fixed or adaptive"):
        configure_teacher_optimization(StatePPORunnerCfg(), learning_rate_schedule="other")
