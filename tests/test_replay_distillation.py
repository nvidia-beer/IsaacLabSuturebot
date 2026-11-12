"""CPU replay plumbing tests using real feed-forward RSL models, not physics evidence."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.runners import DistillationRunner
from tensordict import TensorDict

from isaaclab_suturebot.replay_distillation import TransitionRing, encode_rendered_pixels
from isaaclab_suturebot.tasks.agents import runner_config, student_config


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def observations(step, *, reset_first=False):
    pixels = (torch.arange(2 * 12 * 32 * 48).reshape(2, 12, 32, 48) + step * 19).remainder(256).to(torch.uint8)
    if reset_first:
        pixels[0, :6] = pixels[0, 6:]
    state = torch.arange(86, dtype=torch.float32).reshape(2, 43).div(100) + step * 0.03
    return TensorDict(
        {
            "stereo_rgb": pixels.to(torch.float32).div(255),
            "proprioception": state[:, :17].clone(),
            "teacher_state": state,
        },
        batch_size=[2],
    )


def make_runner(inputs="stereo", **overrides):
    torch.manual_seed(12)
    obs = observations(0)
    cfg = student_config(inputs)
    cfg.num_steps_per_env = 4
    config = runner_config(cfg)
    config["algorithm"].update(
        class_name="isaaclab_suturebot.replay_distillation:ReplayTeacherDistillation",
        replay_expert_capacity=16,
        replay_recent_capacity=8,
        replay_batches=2,
        replay_batch_size=4,
        replay_seed=312,
    )
    config["algorithm"].update(overrides)
    env = SimpleNamespace(get_observations=lambda: obs, num_envs=2, num_actions=6, cfg={}, device="cpu")
    runner = DistillationRunner(env, config, log_dir=None, device="cpu")
    runner.alg.load({"actor_state_dict": copy.deepcopy(runner.alg.teacher.state_dict())}, None, strict=True)
    runner.alg.configure_guidance(1, 2)
    runner.alg.train_mode()
    return runner


def capture(algorithm, step, expected):
    before = observations(step, reset_first=step == 2)
    following = observations(step + 100)
    done = torch.tensor([step == 1, step == 3])
    with torch.inference_mode():
        algorithm.act(before)
        labels = algorithm.transition.privileged_actions.clone()
        for env in range(2):
            expected[step * 2 + env] = {
                "pixels": before["stereo_rgb"][env].clone(),
                "proprioception": before["proprioception"][env].clone(),
                "label": labels[env].clone(),
            }
        algorithm.process_env_step(following, torch.zeros(2), done, {})


def test_every_pixel_byte_and_temporal_channel_roundtrips_exactly():
    original = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16).repeat(2, 12, 1, 1)
    floating = original.to(torch.float32).div(255)
    encoded = encode_rendered_pixels(floating)
    assert encoded.dtype == torch.uint8 and encoded.device.type == "cpu"
    assert torch.equal(encoded, original)
    restored = encoded.to(torch.float32).div(255)
    assert torch.equal(restored.view(torch.int32), floating.view(torch.int32))


@pytest.mark.parametrize("invalid", ["nonquantized", "nan", "outside", "negative_zero", "float64"])
def test_invalid_image_contract_rejected(invalid):
    pixels = torch.zeros(1, 12, 4, 4)
    if invalid == "float64":
        pixels = pixels.double()
    else:
        pixels[0, 0, 0, 0] = {"nonquantized": 0.001, "nan": float("nan"), "outside": 1.1, "negative_zero": -0.0}[
            invalid
        ]
    with pytest.raises(ValueError, match="float32|roundtrip"):
        encode_rendered_pixels(pixels)


def test_ring_capacity_wrap_and_large_batch_keep_only_actual_latest_records():
    ring = TransitionRing(4)
    ring.append({"labels": torch.arange(6, dtype=torch.float32).reshape(6, 1), "id": torch.arange(6)})
    assert ring.size == 4 and ring.total_seen == 6
    assert set(ring.tensors["id"].tolist()) == {2, 3, 4, 5}
    ring.append({"labels": torch.tensor([[6.0], [7.0], [8.0]]), "id": torch.tensor([6, 7, 8])})
    assert ring.size == 4 and ring.total_seen == 9
    assert set(ring.tensors["id"].tolist()) == {5, 6, 7, 8}


@pytest.mark.parametrize("inputs", ["stereo", "stereo-command"])
def test_actual_rsl_updates_retain_expert_trajectory_and_train_only_student(inputs):
    runner = make_runner(inputs)
    algorithm = runner.alg
    teacher_before = {key: value.clone() for key, value in algorithm.teacher.state_dict().items()}
    student_before = {key: value.clone() for key, value in algorithm.student.state_dict().items()}
    expected = {}
    # Two full teacher-guided rollouts include early and late trajectory states.
    for rollout in range(2):
        for step in range(rollout * 4, rollout * 4 + 4):
            capture(algorithm, step, expected)
        loss = algorithm.update()
        assert loss["teacher_fraction"] == 1
        assert torch.isfinite(torch.tensor(loss["behavior"]))
        assert algorithm.num_updates == rollout + 1
    expert_before = {key: value.clone() for key, value in algorithm.expert_replay.tensors.items()}
    assert algorithm.expert_replay.size == 16
    assert algorithm.teacher_fraction == 0.5
    for step in range(8, 12):
        capture(algorithm, step, expected)
    assert algorithm.expert_frozen
    assert algorithm.recent_replay.size == 8
    assert set(algorithm.recent_replay.tensors["transition_id"].tolist()) == set(range(16, 24))
    for key, value in expert_before.items():
        assert torch.equal(value, algorithm.expert_replay.tensors[key])
    sampled_expert, sampled_recent = set(), set()
    for _ in range(128):
        obs, labels, provenance = algorithm.sample_replay_batch()
        assert set(obs.keys()) == ({"stereo_rgb"} if inputs == "stereo" else {"stereo_rgb", "proprioception"})
        assert int(provenance["is_expert"].sum()) == 2
        assert labels.abs().max() <= 1
        for index, transition in enumerate(provenance["transition_id"].tolist()):
            (sampled_expert if provenance["is_expert"][index] else sampled_recent).add(transition)
            torch.testing.assert_close(obs["stereo_rgb"][index], expected[transition]["pixels"], rtol=0, atol=0)
            torch.testing.assert_close(labels[index], expected[transition]["label"], rtol=0, atol=0)
            if inputs == "stereo-command":
                torch.testing.assert_close(
                    obs["proprioception"][index], expected[transition]["proprioception"], rtol=0, atol=0
                )
    assert sampled_expert == set(range(16))  # early and late labels remain reachable
    assert sampled_recent == set(range(16, 24))
    # Record2 was the final pre-reset observation; record4 is the first reset stack.
    assert bool(algorithm.expert_replay.tensors["done"][2])
    assert int(algorithm.expert_replay.tensors["episode_id"][4]) == 1
    assert int(algorithm.expert_replay.tensors["episode_step"][4]) == 0
    reset_pixels = algorithm.expert_replay.tensors["stereo_rgb"][4]
    assert torch.equal(reset_pixels[:6], reset_pixels[6:])
    assert not torch.equal(algorithm.expert_replay.tensors["stereo_rgb"][2], reset_pixels)
    loss = algorithm.update()
    assert loss["teacher_fraction"] == 0.5
    assert algorithm.num_updates == 3 and algorithm.teacher_fraction == 0
    assert algorithm.optimizer.state
    assert algorithm.student.training and not algorithm.teacher.training
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in algorithm.teacher.parameters())
    assert any(not torch.equal(student_before[key], value) for key, value in algorithm.student.state_dict().items())
    for key, value in teacher_before.items():
        torch.testing.assert_close(algorithm.teacher.state_dict()[key], value, rtol=0, atol=0)
    metadata = algorithm.replay_metadata()
    assert metadata["captured_world_transitions"] == 24
    assert metadata["teacher_weights_sha256"] and len(metadata["teacher_weights_sha256"]) == 64
    assert metadata["expert_sample_fraction"] == 0.5 and metadata["buffers_embedded"] is False
    assert "teacher_state" not in algorithm.expert_replay.tensors
    assert algorithm.expert_replay.tensors["stereo_rgb"].dtype == torch.uint8
    inference = observations(12)
    with torch.inference_mode():
        selected_prediction = algorithm.get_policy()(inference.select(*algorithm.student_groups))
        inference["teacher_state"].fill_(float("nan"))
        torch.testing.assert_close(algorithm.get_policy()(inference), selected_prediction, rtol=0, atol=0)


def test_clean_labels_bounded_even_when_teacher_mean_exceeds_action_limits():
    runner = make_runner()
    algorithm = runner.alg
    with torch.no_grad():
        for parameter in algorithm.teacher.parameters():
            parameter.zero_()
        list(algorithm.teacher.mlp.modules())[-1].bias.fill_(3)
    with torch.inference_mode():
        actions = algorithm.act(observations(0))
        assert torch.equal(actions, torch.ones_like(actions))
        algorithm.process_env_step(observations(1), torch.zeros(2), torch.zeros(2, dtype=torch.bool), {})
    assert torch.equal(algorithm.expert_replay.tensors["labels"][:2], torch.ones(2, 6))


def test_checkpoint_is_small_marks_replay_and_requires_explicit_weights_only_restart():
    original = make_runner()
    for step in range(4):
        capture(original.alg, step, {})
    original.alg.update()
    payload = original.alg.save()
    marker = payload["replay_distillation"]
    assert marker["schema_version"] == 1 and marker["buffers_embedded"] is False
    assert marker["full_training_resume_supported"] is False
    assert "tensors" not in marker and "stereo_rgb" not in payload
    restored = make_runner()
    before = {key: value.clone() for key, value in restored.alg.student.state_dict().items()}
    for load_cfg in (None, {"iteration": True}, {"optimizer": True, "iteration": False}):
        with pytest.raises(ValueError, match="cannot resume"):
            restored.alg.load(payload, load_cfg, strict=True)
    for key, value in before.items():
        assert torch.equal(value, restored.alg.student.state_dict()[key])
    teacher = {key: value.clone() for key, value in restored.alg.teacher.state_dict().items()}
    assert (
        restored.alg.load(
            payload, {"student": True, "teacher": False, "optimizer": False, "iteration": False}, strict=True
        )
        is False
    )
    for key, value in original.alg.student.state_dict().items():
        torch.testing.assert_close(restored.alg.student.state_dict()[key], value, rtol=0, atol=0)
    for key, value in teacher.items():
        assert torch.equal(value, restored.alg.teacher.state_dict()[key])
    assert not restored.alg.optimizer.state and restored.alg.expert_replay.size == 0
    policy = restored.get_inference_policy()
    assert torch.isfinite(policy(observations(0))).all()


@pytest.mark.parametrize(
    "setting",
    [
        {"replay_batch_size": 3},
        {"replay_batches": 0},
        {"replay_expert_capacity": 0},
        {"replay_recent_capacity": -1},
        {"replay_seed": True},
    ],
)
def test_invalid_replay_settings_fail_early(setting):
    with pytest.raises(ValueError, match="Replay"):
        make_runner(**setting)


def test_without_teacher_only_capture_replay_fails_instead_of_silently_changing_mixture():
    runner = make_runner()
    runner.alg.configure_guidance(0, 0)
    for step in range(4):
        capture(runner.alg, step, {})
    assert runner.alg.expert_replay.size == 0
    with pytest.raises(ValueError, match="teacher-only"):
        runner.alg.update()


def test_teacher_only_capture_rejects_inconsistent_executed_action_provenance():
    runner = make_runner()
    with torch.inference_mode():
        runner.alg.act(observations(0))
        runner.alg.transition.actions[0, 0] += 0.1
        with pytest.raises(ValueError, match="executed actions equal"):
            runner.alg.process_env_step(observations(1), torch.zeros(2), torch.zeros(2, dtype=torch.bool), {})
    assert runner.alg.expert_replay.size == 0 and runner.alg.recent_replay.size == 0
