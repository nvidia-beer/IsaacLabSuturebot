"""CPU Gaussian exploration overrides preserve deterministic policy behavior."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner
from tensordict import TensorDict

from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config, student_config
from isaaclab_suturebot.train import main, parser
from isaaclab_suturebot.training_options import (
    apply_action_std_override,
    apply_exploration_options,
    exploration_checkpoint_metadata,
    validate_action_std,
)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner(mode):
    torch.manual_seed(71)
    state = torch.randn(2, 43)
    obs = TensorDict(
        {
            "policy": state,
            "critic": state.clone(),
            "teacher_state": state.clone(),
            "stereo_rgb": torch.rand(2, 12, 32, 48),
        },
        batch_size=[2],
    )
    cfg = StatePPORunnerCfg() if mode == "teacher" else student_config("stereo")
    cfg.device, cfg.num_steps_per_env = "cpu", 1
    env = SimpleNamespace(get_observations=lambda: obs, cfg={}, num_envs=2, num_actions=6, device="cpu")
    runner_type = OnPolicyRunner if mode == "teacher" else DistillationRunner
    runner = runner_type(env, runner_config(cfg), log_dir=None, device="cpu")
    model = runner.alg.actor if mode == "teacher" else runner.alg.student
    return runner, model, obs


def assert_tree_equal(before, after):
    if isinstance(before, torch.Tensor):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            assert_tree_equal(before[key], after[key])
    elif isinstance(before, (list, tuple)):
        assert len(before) == len(after)
        for a, b in zip(before, after, strict=True):
            assert_tree_equal(a, b)
    else:
        assert before == after


@pytest.mark.parametrize("mode", ["teacher", "student"])
def test_actual_checkpoint_override_changes_sampling_only_after_load(mode, tmp_path):
    original, model, obs = make_runner(mode)
    original.alg.optimizer.zero_grad()
    (model(obs).square().mean() + model.distribution.log_std_param.square().mean()).backward()
    original.alg.optimizer.step()
    path = tmp_path / "checkpoint.pt"
    torch.save({**original.alg.save(), "iter": 9, "infos": {}}, path)
    restored, model, obs = make_runner(mode)
    restored.load(str(path), map_location="cpu")
    optimizer = copy.deepcopy(restored.alg.optimizer.state_dict())
    teacher = copy.deepcopy(restored.alg.teacher.state_dict()) if mode == "student" else None
    before = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        means = model(obs).clone()
        model(obs, stochastic_output=True)
    report = apply_exploration_options(model, value=0.01)
    torch.testing.assert_close(model(obs), means, rtol=0, atol=0)
    assert_tree_equal(optimizer, restored.alg.optimizer.state_dict())
    assert restored.current_learning_iteration == 9
    for key, value in before.items():
        if key != "distribution.log_std_param":
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    if mode == "student":
        assert_tree_equal(teacher, restored.alg.teacher.state_dict())
    assert report["effective_action_std_after_load"] == pytest.approx([0.01] * 6)
    assert report["effective_std_range_after_load"][0] <= 0.01
    assert model.distribution.log_std_range[0] <= math.log(0.01)
    # Exercise RSL's real cached distribution and sample(), not just a metadata calculation.
    torch.testing.assert_close(model.distribution.std, torch.full((2, 6), 0.01), rtol=1e-6, atol=0)
    model.distribution.update(torch.zeros(16000, 6))
    sampled = model.distribution.sample()
    assert sampled.std().item() == pytest.approx(0.01, rel=0.015)
    assert sampled.mean().abs().item() < 0.0001


def test_resumed_limits_preserve_learned_std_without_reapplying_initial_override(tmp_path):
    runner, model, _ = make_runner("teacher")
    report = apply_exploration_options(model, value=0.01)
    with torch.no_grad():
        model.distribution.log_std_param.fill_(math.log(0.012))
    path = tmp_path / "learned.pt"
    metadata = {"mode": "teacher", "exploration": report, "validated_checkpoint_sha256": "fixture-sha"}
    torch.save({**runner.alg.save(), "iter": 3, "infos": metadata}, path)
    restored, model, obs = make_runner("teacher")
    restored.load(str(path), map_location="cpu")
    before = copy.deepcopy(model.state_dict())
    report = apply_exploration_options(model, checkpoint_metadata=metadata)
    assert_tree_equal(before, model.state_dict())
    assert report["requested_action_std"] is None
    assert report["effective_action_std_after_load"] == pytest.approx([0.012] * 6)
    assert report["effective_std_range_after_load"] == [0.01, 0.3]
    assert report["inherited_limits_checkpoint_sha256"] == "fixture-sha"
    model(obs, stochastic_output=True)
    assert model.distribution.std[0].tolist() == pytest.approx([0.012] * 6)


@pytest.mark.parametrize("mode", ["teacher", "student"])
def test_omitted_option_preserves_default_model_optimizer_and_both_ranges(mode):
    runner, model, _ = make_runner(mode)
    before, optimizer = copy.deepcopy(model.state_dict()), copy.deepcopy(runner.alg.optimizer.state_dict())
    ranges = (list(model.distribution.std_range), list(model.distribution.log_std_range))
    report = apply_exploration_options(model)
    assert_tree_equal(before, model.state_dict())
    assert_tree_equal(optimizer, runner.alg.optimizer.state_dict())
    assert ranges == (model.distribution.std_range, model.distribution.log_std_range)
    assert report["requested_action_std"] is None


def test_distillation_never_inherits_primary_teachers_exploration_and_transfer_prefers_student():
    teacher = {"mode": "teacher", "exploration": {"effective_std_range_after_load": [0.01, 0.3]}}
    student = {"mode": "student", "exploration": {"effective_std_range_after_load": [0.001, 1e6]}}
    assert exploration_checkpoint_metadata("student", teacher) is None
    assert exploration_checkpoint_metadata("student", teacher, student) is student
    assert exploration_checkpoint_metadata("student", student) is student
    assert exploration_checkpoint_metadata("teacher", teacher) is teacher


@pytest.mark.parametrize("value", [0, -0.01, 1e-7, 0.301, float("nan"), float("inf"), True])
def test_invalid_action_std_rejected(value):
    with pytest.raises(ValueError, match="within"):
        validate_action_std(value)


@pytest.mark.parametrize("limits", [[0, 0.3], [0.1, 0.01], [float("nan"), 0.3], [0.01], "bad"])
def test_malformed_inherited_limits_rejected_before_mutation(limits):
    _, model, _ = make_runner("teacher")
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="limits are invalid"):
        apply_exploration_options(
            model, checkpoint_metadata={"exploration": {"effective_std_range_after_load": limits}}
        )
    assert_tree_equal(before, model.state_dict())
    assert model.distribution.std_range == [0.05, 0.3]


def test_shared_cli_option_defaults_off_and_invalid_value_rejects_before_gate(monkeypatch):
    assert parser().parse_args([]).action_std is None
    for mode in ("teacher", "student"):
        assert parser().parse_args(["--mode", mode, "--action-std", "0.01"]).action_std == 0.01
    monkeypatch.setattr("sys.argv", ["train", "--action-std", "0"])
    with pytest.raises(ValueError, match="within"):
        main()
    with pytest.raises(ValueError, match="log Gaussian"):
        apply_action_std_override(torch.nn.Linear(2, 2), 0.01)
