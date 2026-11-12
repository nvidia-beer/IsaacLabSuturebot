"""CPU mixture contracts; mocked workers are plumbing fixtures, not physics evidence."""

from __future__ import annotations

import copy
import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from isaaclab_suturebot.feedback_reference import FeedbackReferenceParameters
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.pretrain import (
    collect_reference,
    exploration_actions,
    load_dataset,
    main,
    teacher_algorithm,
    validate_dataset,
)
from isaaclab_suturebot.reference_rollout import FrozenStateRollout, rollout_commands, validate_rollout_options


@pytest.fixture
def checkpoint(tmp_path):
    states = np.random.default_rng(15).normal(0, 0.2, (16, 43)).astype(np.float32)
    algorithm, obs, configuration = teacher_algorithm(states, teacher_action_history=False)
    algorithm.actor.update_normalization(obs)
    algorithm.critic.update_normalization(obs)
    evidence = {
        "solver_fingerprint": "fixture-physical-source",
        "runtime_identity": {
            "physical_configuration": {"dt": 1 / 60},
            "assets": {"pad": "fixture"},
            "dependencies": {},
        },
    }
    metadata = {
        **evidence,
        "mode": "teacher",
        "stage": "extract",
        "teacher_action_history": False,
        "environment_configuration": {"teacher_action_history": False},
        "runner_configuration": configuration,
    }
    path = tmp_path / "teacher.pt"
    torch.save({**algorithm.save(), "infos": metadata, "iter": 0}, path)
    return path, evidence, algorithm.actor, states


@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_mixture_executes_raw_policy_mean_blend_then_seeded_noise_and_clip(fraction):
    labels = np.full((8, 6), 0.8, dtype=np.float32)
    policy = np.full((8, 6), -1.5, dtype=np.float32)
    originals = labels.copy(), policy.copy()
    actual = rollout_commands(labels, policy, reference_fraction=fraction, noise_std=0.2, rng=np.random.default_rng(7))
    expected = np.clip(
        fraction * labels + (1 - fraction) * policy + np.random.default_rng(7).normal(0, 0.2, labels.shape), -1, 1
    ).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(labels, originals[0])
    np.testing.assert_array_equal(policy, originals[1])
    assert not np.shares_memory(actual, labels)
    if fraction == 1:
        np.testing.assert_array_equal(actual, exploration_actions(labels, noise_std=0.2, rng=np.random.default_rng(7)))


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_fraction_rejected(fraction):
    with pytest.raises(ValueError, match="fraction"):
        validate_rollout_options("teacher.pt", fraction, reference="feedback")


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--rollout-checkpoint", "teacher.pt"], "together"),
        (["--reference-fraction", "0.5"], "together"),
        (["--rollout-checkpoint", "teacher.pt", "--reference-fraction", "0.5"], "feedback"),
        (
            [
                "--fit-only",
                "--reference",
                "feedback",
                "--rollout-checkpoint",
                "teacher.pt",
                "--reference-fraction",
                "0.5",
            ],
            "fit-only",
        ),
    ],
)
def test_cli_rejects_inapplicable_options_before_output_or_collection(monkeypatch, arguments, message):
    collect = Mock()
    output = Mock()
    monkeypatch.setattr("isaaclab_suturebot.pretrain.collect_reference", collect)
    monkeypatch.setattr("isaaclab_suturebot.pretrain.prepare_output_directory", output)
    monkeypatch.setattr("sys.argv", ["pretrain", *arguments])
    with pytest.raises(ValueError, match=message):
        main()
    collect.assert_not_called()
    output.assert_not_called()


@pytest.mark.parametrize("collect_only", [True, False])
def test_collection_cli_forwards_explicit_mixture_in_both_modes(monkeypatch, tmp_path, collect_only):
    collect = Mock(return_value={"demonstration_success_rate": 0.0})
    fit = Mock(return_value={"training_method": "fixture", "bc_action_mse_after": 0.1})
    monkeypatch.setattr("isaaclab_suturebot.pretrain.collect_reference", collect)
    monkeypatch.setattr("isaaclab_suturebot.pretrain.fit_teacher", fit)
    monkeypatch.setattr("isaaclab_suturebot.pretrain.load_dataset", lambda path: ({}, {"stage": "extract"}))
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    arguments = [
        "pretrain",
        "--stage",
        "extract",
        "--reference",
        "feedback",
        "--rollout-checkpoint",
        "teacher.pt",
        "--reference-fraction",
        "0.25",
        "--output",
        str(tmp_path / "fit"),
    ]
    if collect_only:
        arguments.append("--collect-only")
    monkeypatch.setattr("sys.argv", arguments)
    main()
    assert collect.call_args.kwargs["reference_fraction"] == 0.25
    assert str(collect.call_args.kwargs["rollout_checkpoint"]) == "teacher.pt"
    assert fit.call_count == int(not collect_only)


def test_loaded_cpu_actor_restores_mask_means_and_frozen_normalizer(checkpoint):
    path, evidence, original_actor, states = checkpoint
    rng_state = torch.get_rng_state().clone()
    rollout = FrozenStateRollout(path, stage="extract", evidence=evidence, reference_fraction=0.5)
    assert torch.equal(torch.get_rng_state(), rng_state)
    before = {key: value.clone() for key, value in rollout.actor.state_dict().items()}
    original = states.copy()
    states[:, 30:36] = 900
    with torch.inference_mode():
        expected = original_actor(
            TensorDict(
                {"policy": torch.from_numpy(teacher_states(states, action_history=False))}, batch_size=[len(states)]
            )
        ).numpy()
    np.testing.assert_array_equal(rollout(states), expected)
    np.testing.assert_array_equal(rollout(original), expected)
    assert all(torch.equal(before[key], value) for key, value in rollout.actor.state_dict().items())
    assert all(
        not parameter.requires_grad and parameter.device.type == "cpu" for parameter in rollout.actor.parameters()
    )
    assert rollout.actor.training is False
    assert rollout.metadata["teacher_action_history"] is False
    assert rollout.metadata["inference_device"] == "cpu"
    assert rollout.metadata["checkpoint_sha256"] == rollout.checkpoint_metadata["validated_checkpoint_sha256"]
    states[:, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        rollout(states)


@pytest.mark.parametrize("mismatch", ["stage", "solver", "runtime", "mask", "group", "student", "weights"])
def test_invalid_checkpoint_fails_before_physical_workers(monkeypatch, checkpoint, tmp_path, mismatch):
    path, evidence, _actor, _states = checkpoint
    payload = torch.load(path, weights_only=False)
    metadata = payload["infos"]
    if mismatch == "stage":
        metadata["stage"] = "exit"
    elif mismatch == "solver":
        metadata["solver_fingerprint"] = "different"
    elif mismatch == "runtime":
        metadata["runtime_identity"]["assets"] = {"pad": "different"}
    elif mismatch == "mask":
        metadata["environment_configuration"]["teacher_action_history"] = True
    elif mismatch == "group":
        metadata["runner_configuration"]["obs_groups"]["actor"] = ["teacher_state"]
    elif mismatch == "student":
        metadata["mode"] = "student"
        payload["student_state_dict"] = payload.pop("actor_state_dict")
        payload["teacher_state_dict"] = {}
    elif mismatch == "weights":
        payload["actor_state_dict"]["mlp.0.weight"][0, 0] = float("nan")
    torch.save(payload, path)
    pool = Mock()
    monkeypatch.setattr("newton_solver_suturebot.parallel.ParallelSutureScenes", pool)
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", lambda *args, **kwargs: evidence)
    with pytest.raises(ValueError):
        collect_reference(
            tmp_path / "collection.npz",
            gate="unused",
            stage="extract",
            reference="feedback",
            rollout_checkpoint=path,
            reference_fraction=0.5,
        )
    pool.assert_not_called()


def test_checkpoint_replacement_after_load_is_rejected(checkpoint):
    path, evidence, _actor, _states = checkpoint
    rollout = FrozenStateRollout(path, stage="extract", evidence=evidence, reference_fraction=0.5)
    path.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="changed"):
        rollout.verify_unchanged()


def test_collector_keeps_feedback_labels_real_executed_history_and_reports_progress(
    monkeypatch, checkpoint, tmp_path, capsys
):
    path, evidence, _actor, _states = checkpoint

    class Pool:
        def __init__(self):
            self.tick = 0
            self.commands = []
            self.reset_ids = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def observe(self):
            return [
                {
                    "env_id": i,
                    "needle_velocity": np.zeros(6),
                    "diagnostics": {
                        "physical_time_s": self.tick / 60,
                        "interaction_events": [],
                        "status": "outside",
                    },
                }
                for i in range(8)
            ]

        def geometry(self):
            return {"entry_position": [0, 0, 0], "exit_position": [1, 0, 0], "ready_pose": [0, 0, 0, 0, 0, 0, 1]}

        def step(self, commands):
            self.commands.append(commands.copy())
            self.tick += 1
            return self.observe()

        def reset(self, ids):
            self.reset_ids.append(ids.copy())
            return [self.observe()[i] for i in ids]

    class Task:
        tolerance = 0.001

        def __init__(self, *args, **kwargs):
            self.steps = np.zeros(8, dtype=int)

        def features(self, observations, previous):
            states = np.full((8, 43), 0.1, dtype=np.float32)
            states[:, 30:36] = previous
            return states

        def update(self, observations, executed):
            self.steps += 1
            done = self.steps == 61
            return executed.sum(1), done, {"success": done, "failure": np.zeros(8, dtype=bool)}

        def reset(self, ids):
            self.steps[ids] = 0

    class Feedback:
        parameters = FeedbackReferenceParameters()

        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, observations):
            # The labeler receives real snapshots, not masked teacher features.
            assert observations[0]["diagnostics"]["physical_time_s"] >= 0
            return np.full((len(observations), 6), 0.25, dtype=np.float32)

    pool = Pool()
    monkeypatch.setattr("newton_solver_suturebot.parallel.ParallelSutureScenes", lambda *args, **kwargs: pool)
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", lambda *args, **kwargs: evidence)
    monkeypatch.setattr("isaaclab_suturebot.pretrain.TaskProgress", Task)
    monkeypatch.setattr("isaaclab_suturebot.feedback_reference.FeedbackReferenceController", Feedback)
    dataset = tmp_path / "mixture.npz"
    collect_reference(
        dataset,
        gate="unused",
        stage="extract",
        reference="feedback",
        episodes_per_env=2,
        episode_seconds=2,
        rollout_checkpoint=path,
        reference_fraction=0.5,
        action_noise_std=0,
    )
    arrays, metadata = load_dataset(dataset)
    assert metadata["rollout_mixture"]["reference_fraction"] == 0.5
    assert metadata["rollout_mixture"]["teacher_action_history"] is False
    assert metadata["collection_method"] == "finite_servo_feedback_state_policy_mixture"
    assert "reference_rollout.py" in metadata["task_reference_source_sha256"]
    np.testing.assert_array_equal(arrays["actions"], 0.25)
    np.testing.assert_array_equal(arrays["executed_actions"], np.concatenate(pool.commands))
    np.testing.assert_array_equal(arrays["rewards"], arrays["executed_actions"].sum(1))
    assert not np.array_equal(arrays["actions"], arrays["executed_actions"])
    assert pool.reset_ids == [list(range(8))]
    for episode in np.unique(arrays["episode_ids"]):
        rows = np.flatnonzero(arrays["episode_ids"] == episode)
        np.testing.assert_array_equal(arrays["states"][rows[0], 30:36], 0)
        np.testing.assert_array_equal(arrays["states"][rows[1:], 30:36], arrays["executed_actions"][rows[:-1]])
    progress = [
        json.loads(line)["collection_progress"]
        for line in capsys.readouterr().out.splitlines()
        if '"collection_progress"' in line
    ]
    assert [(item["vector_steps"], item["transitions"], item["completed_episodes"]) for item in progress] == [
        (60, 480, 0),
        (61, 488, 8),
        (120, 960, 8),
        (122, 976, 16),
    ]
    assert progress[-1]["successful_episodes"] == 16
    for changes in [
        {"rollout_mixture": None},
        {"rollout_mixture": metadata["rollout_mixture"] | {"reference_fraction": 1}},
        {"rollout_mixture": metadata["rollout_mixture"] | {"checkpoint_sha256": "not-a-hash"}},
        {"rollout_mixture": metadata["rollout_mixture"] | {"teacher_action_history": "false"}},
        {"rollout_mixture": metadata["rollout_mixture"] | {"checkpoint_stage": "exit"}},
        {"rollout_mixture": metadata["rollout_mixture"] | {"schema_version": True}},
    ]:
        with pytest.raises(ValueError):
            validate_dataset(copy.deepcopy(arrays), metadata | changes)
