"""Explicit teacher optimizer restart preserves model state and remains trainable."""

from __future__ import annotations

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, runner_config
from isaaclab_suturebot.train import main, parser
from isaaclab_suturebot.training_options import (
    apply_exploration_options,
    apply_teacher_normalization_options,
    apply_teacher_optimization_overrides,
    apply_teacher_optimizer_reset,
    validate_optimizer_reset,
)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner():
    torch.manual_seed(713)
    state = torch.randn(2, 43)
    obs = TensorDict({"policy": state, "critic": state.clone()}, batch_size=[2])
    env = SimpleNamespace(get_observations=lambda: obs, cfg={}, num_envs=2, num_actions=6, device="cpu")
    cfg = StatePPORunnerCfg()
    cfg.device, cfg.num_steps_per_env = "cpu", 2
    cfg.algorithm.num_learning_epochs, cfg.algorithm.num_mini_batches = 1, 1
    cfg.algorithm.schedule = "fixed"
    runner = OnPolicyRunner(env, runner_config(cfg), log_dir=None, device="cpu")
    for role in ("actor", "critic"):
        getattr(runner.alg, role).obs_normalizer.update(torch.randn(64, 43))
    return runner, obs


def update(algorithm, obs):
    algorithm.train_mode()
    with torch.inference_mode():
        for _ in range(2):
            actions = algorithm.act(obs)
            algorithm.process_env_step(obs, 0.1 - actions.square().sum(1), torch.zeros(2, dtype=torch.bool), {})
        algorithm.compute_returns(obs)
    losses = algorithm.update()
    assert all(torch.isfinite(torch.tensor(value)).item() for value in losses.values())


def assert_tensor_dict_equal(first, second):
    assert first.keys() == second.keys()
    for key in first:
        assert torch.equal(first[key], second[key]), key


def test_actual_checkpoint_reset_preserves_models_groups_and_fresh_ppo_step(tmp_path):
    source, obs = make_runner()
    update(source.alg, obs)
    update(source.alg, obs)
    path = tmp_path / "teacher.pt"
    torch.save({**source.alg.save(), "iter": 7, "infos": {}}, path)
    restored, _ = make_runner()
    restored.load(str(path), map_location="cpu")
    algorithm = restored.alg
    apply_teacher_normalization_options(algorithm, requested=True, checkpoint_loaded=True)
    before = {role: copy.deepcopy(getattr(algorithm, role).state_dict()) for role in ("actor", "critic")}
    until = {role: getattr(algorithm, role).obs_normalizer.until for role in before}
    optimizer, state = algorithm.optimizer, algorithm.optimizer.state
    groups = copy.deepcopy(optimizer.state_dict()["param_groups"])
    parameter_ids = [[id(parameter) for parameter in group["params"]] for group in optimizer.param_groups]
    count = len(state)
    assert count > 0 and all(int(value["step"]) == 2 for value in state.values())
    report = apply_teacher_optimizer_reset(algorithm, requested=True)
    assert algorithm.optimizer is optimizer and optimizer.state is state
    assert not state and report["cleared_optimizer_state_entries"] == count
    assert report["requested_reset_optimizer"] and report["effective_optimizer_reset"]
    assert report["optimizer_state_entries_after_reset"] == 0
    assert optimizer.state_dict()["param_groups"] == groups
    assert [[id(p) for p in group["params"]] for group in optimizer.param_groups] == parameter_ids
    assert restored.current_learning_iteration == 7
    for role in before:
        assert_tensor_dict_equal(before[role], getattr(algorithm, role).state_dict())
        assert getattr(algorithm, role).obs_normalizer.until == until[role]
    # Existing explicit overrides run after reset and remain effective.
    apply_teacher_optimization_overrides(algorithm, learning_rate=3e-5, learning_rate_schedule="fixed")
    exploration = apply_exploration_options(algorithm.actor, value=0.01)
    assert exploration["effective_action_std_after_load"] == pytest.approx([0.01] * 6)
    assert optimizer.param_groups[0]["lr"] == 3e-5
    update(algorithm, obs)
    assert optimizer.state and all(int(value["step"]) == 1 for value in optimizer.state.values())
    assert all(value["exp_avg"].isfinite().all() for value in optimizer.state.values())
    for role in before:
        model = getattr(algorithm, role)
        assert_tensor_dict_equal(
            {key: value for key, value in before[role].items() if key.startswith("obs_normalizer.")},
            {key: value for key, value in model.state_dict().items() if key.startswith("obs_normalizer.")},
        )
        assert any(not torch.equal(value, model.state_dict()[key]) for key, value in before[role].items())


def test_omitted_flag_preserves_loaded_moments_and_is_not_inherited():
    runner, obs = make_runner()
    update(runner.alg, obs)
    before = copy.deepcopy(runner.alg.optimizer.state_dict())
    assert parser().parse_args([]).reset_optimizer is False
    report = apply_teacher_optimizer_reset(runner.alg)
    assert not report["requested_reset_optimizer"] and not report["effective_optimizer_reset"]
    assert report["cleared_optimizer_state_entries"] == 0
    after = runner.alg.optimizer.state_dict()
    assert before["param_groups"] == after["param_groups"]
    for key in before["state"]:
        assert_tensor_dict_equal(before["state"][key], after["state"][key])


@pytest.mark.parametrize("flags", [["--mode", "student", "--checkpoint", "x.pt"], ["--mode", "teacher"]])
def test_invalid_flag_rejected_before_gate_or_physics(monkeypatch, flags):
    gate = Mock(side_effect=AssertionError("Invalid optimizer reset reached gate"))
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", gate)
    monkeypatch.setattr("sys.argv", ["train", "--reset-optimizer", *flags])
    with pytest.raises(ValueError, match="--mode teacher|--checkpoint"):
        main()
    gate.assert_not_called()


def test_reset_validation_and_empty_optimizer_are_explicit():
    validate_optimizer_reset("student")
    validate_optimizer_reset("teacher", requested=True, checkpoint="teacher.pt")
    with pytest.raises(ValueError, match="boolean"):
        validate_optimizer_reset("teacher", requested=1, checkpoint="teacher.pt")
    runner, _ = make_runner()
    report = apply_teacher_optimizer_reset(runner.alg, requested=True)
    assert report["effective_optimizer_reset"] and report["cleared_optimizer_state_entries"] == 0


@pytest.mark.parametrize("outcome", ["complete", "interrupt"])
def test_main_resets_after_load_before_overrides_and_serializes_result(tmp_path, monkeypatch, outcome):
    events = []
    runner, _ = make_runner()
    optimizer = runner.alg.optimizer
    parameter = optimizer.param_groups[0]["params"][0]

    def load(*args, **kwargs):
        assert not optimizer.state
        optimizer.state[parameter] = {"step": torch.tensor(17.0), "exp_avg": torch.ones_like(parameter)}
        events.append("load")

    def exploration(*args, **kwargs):
        assert not optimizer.state
        events.append("override")
        return {}

    def learn(*args, **kwargs):
        assert events == ["load", "override"]
        assert not optimizer.state and optimizer.param_groups[0]["lr"] == 3e-5
        runner.current_learning_iteration = 1
        runner.logger.tot_timesteps = 4
        if outcome == "interrupt":
            raise KeyboardInterrupt

    runner.load, runner.learn = load, learn
    saved = {}
    runner.save = lambda path, infos: saved.update({str(path): copy.deepcopy(infos)})
    env = SimpleNamespace(close=Mock())
    monkeypatch.setattr(
        "isaaclab_suturebot.scaling.validate_gate",
        lambda *a, **kw: {"device": "cpu", "solver_fingerprint": "test", "runtime_identity": {}},
    )
    monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_checkpoint", lambda *a, **kw: {"mode": "teacher"})
    monkeypatch.setattr("isaaclab.app.launch_simulation", lambda *a, **kw: nullcontext())
    monkeypatch.setattr("isaaclab_suturebot.tasks.env.SutureEnv", lambda cfg: env)
    monkeypatch.setattr("isaaclab_rl.rsl_rl.RslRlVecEnvWrapper", lambda obj, **kw: obj)
    monkeypatch.setattr("rsl_rl.runners.OnPolicyRunner", lambda *a, **kw: runner)
    monkeypatch.setattr("isaaclab_suturebot.training_options.apply_exploration_options", exploration)
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            "--mode",
            "teacher",
            "--device",
            "cpu",
            "--num-envs",
            "2",
            "--steps-per-env",
            "1",
            "--iterations",
            "2",
            "--checkpoint",
            "teacher.pt",
            "--reset-optimizer",
            "--learning-rate",
            "3e-5",
            "--output",
            str(tmp_path),
        ],
    )
    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            main()
    else:
        main()
    metadata = json.loads((tmp_path / "run.json").read_text())
    result = metadata["teacher_optimization"]
    assert result["requested_reset_optimizer"] and result["effective_optimizer_reset"]
    assert result["cleared_optimizer_state_entries"] == 1 and result["optimizer_state_entries_after_reset"] == 0
    assert result["effective_optimizer_learning_rates_after_load"] == [3e-5]
    assert next(iter(saved.values()))["teacher_optimization"] == result
    env.close.assert_called_once()
