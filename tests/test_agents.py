"""Construct the real CPU teacher/CNN and verify the student cannot read state."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

from isaaclab_suturebot.curriculum import PROPRIOCEPTION_DIM, STATE_DIM
from isaaclab_suturebot.data import load_recording
from isaaclab_suturebot.tasks.agents import (
    BoundedTeacherDistillation,
    StatePPORunnerCfg,
    StereoDistillationRunnerCfg,
    runner_config,
    student_config,
)
from isaaclab_suturebot.tasks.env_cfg import FreeNeedleEnvCfg, SutureEnvCfg, SutureStereoEnvCfg


def observations(batch=2):
    cfg = SutureStereoEnvCfg()
    return TensorDict(
        {
            "policy": torch.zeros(batch, STATE_DIM),
            "critic": torch.zeros(batch, STATE_DIM),
            "teacher_state": torch.zeros(batch, STATE_DIM),
            "proprioception": torch.zeros(batch, PROPRIOCEPTION_DIM),
            "stereo_rgb": torch.zeros(batch, 6 * cfg.stereo_history, cfg.image_height, cfg.image_width),
        },
        batch_size=[batch],
    )


def build_model(cfg, role, obs, output_dim=6):
    cls, kwargs = resolve_class(cfg[role])
    return cls(obs, cfg["obs_groups"], role, output_dim, **kwargs).eval()


class AgentContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(42)
        self.obs = observations()

    def test_native_config_dimensions_match_task_feature_contract(self):
        cfg = SutureEnvCfg()
        self.assertEqual(cfg.action_space, 7)
        self.assertEqual(cfg.observation_space, 72)
        self.assertEqual(cfg.state_space, 72)
        self.assertEqual(FreeNeedleEnvCfg().action_space, 6)
        self.assertEqual(FreeNeedleEnvCfg().observation_space, STATE_DIM)
        self.assertEqual(FreeNeedleEnvCfg().state_space, STATE_DIM)
        self.assertFalse(cfg.stereo)
        self.assertTrue(SutureStereoEnvCfg().stereo)

    def test_configured_teacher_and_critic_construct_with_installed_rsl_rl(self):
        cfg = runner_config(StatePPORunnerCfg())
        actor = build_model(cfg, "actor", self.obs)
        critic = build_model(cfg, "critic", self.obs, 1)
        self.assertEqual(actor.obs_dim, STATE_DIM)
        self.assertEqual(critic.obs_dim, STATE_DIM)
        self.assertEqual(actor(self.obs).shape, (2, 6))
        self.assertEqual(critic(self.obs).shape, (2, 1))

    def test_default_cnn_student_selects_only_stereo_images(self):
        cfg = runner_config(StereoDistillationRunnerCfg())
        self.assertEqual(cfg["obs_groups"]["student"], ["stereo_rgb"])
        student = build_model(cfg, "student", self.obs)
        self.assertEqual(student.obs_dim, 0)
        self.assertEqual(student.obs_groups, [])
        self.assertEqual(student.obs_groups_2d, ["stereo_rgb"])
        self.assertFalse(cfg["student"]["obs_normalization"])
        self.assertEqual(student(self.obs).shape, (2, 6))

    def test_explicit_command_variant_retains_legacy_17d_inputs(self):
        cfg = runner_config(student_config("stereo-command"))
        student = build_model(cfg, "student", self.obs)
        self.assertEqual(cfg["obs_groups"]["student"], ["stereo_rgb", "proprioception"])
        self.assertEqual(student.obs_dim, PROPRIOCEPTION_DIM)
        self.assertEqual(student.obs_groups, ["proprioception"])
        self.assertTrue(cfg["student"]["obs_normalization"])
        self.assertEqual(student(self.obs).shape, (2, 6))
        # A command variant must not mutate later default configurations.
        self.assertEqual(student_config().obs_groups["student"], ["stereo_rgb"])

    def test_poisoning_every_nonimage_group_cannot_change_default_student_actions(self):
        student = build_model(runner_config(StereoDistillationRunnerCfg()), "student", self.obs)
        with torch.no_grad():
            before = student(self.obs)
            poisoned = self.obs.clone()
            for name in ("policy", "critic", "teacher_state", "proprioception"):
                poisoned[name].fill_(float("nan"))
            after = student(poisoned)
        self.assertTrue(torch.isfinite(after).all())
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_command_variant_still_excludes_privileged_teacher_channels(self):
        student = build_model(runner_config(student_config("stereo-command")), "student", self.obs)
        with torch.no_grad():
            before = student(self.obs)
            poisoned = self.obs.clone()
            for name in ("policy", "critic", "teacher_state"):
                poisoned[name].fill_(float("nan"))
            torch.testing.assert_close(before, student(poisoned), rtol=0, atol=0)

    def test_both_input_variants_complete_real_rollout_and_distillation_update(self):
        for inputs in ("stereo", "stereo-command"):
            with self.subTest(inputs=inputs):
                cfg = runner_config(student_config(inputs))
                obs = self.obs.clone()
                obs["stereo_rgb"] = torch.rand_like(obs["stereo_rgb"])
                if inputs == "stereo":
                    # Teacher needs teacher_state for labels; the student must
                    # ignore even invalid command channels during optimization.
                    obs["proprioception"].fill_(float("nan"))
                student = build_model(cfg, "student", obs)
                teacher = build_model(cfg, "teacher", obs)
                storage = RolloutStorage("distillation", 2, 2, obs, [6], "cpu")
                algorithm = BoundedTeacherDistillation(
                    student,
                    teacher,
                    storage,
                    gradient_length=1,
                    num_learning_epochs=2,
                )
                before = {key: value.clone() for key, value in student.state_dict().items()}
                with torch.inference_mode():
                    for _ in range(2):
                        self.assertTrue(torch.isfinite(algorithm.act(obs)).all())
                        algorithm.process_env_step(obs, torch.zeros(2), torch.zeros(2, dtype=torch.long), {})
                losses = algorithm.update()
                self.assertTrue(torch.isfinite(torch.tensor(losses["behavior"])))
                self.assertTrue(torch.isfinite(student(obs)).all())
                self.assertTrue(any(not torch.equal(before[key], value) for key, value in student.state_dict().items()))

    def test_student_output_depends_on_both_stereo_eyes(self):
        student = build_model(runner_config(StereoDistillationRunnerCfg()), "student", self.obs)
        pixels = torch.rand_like(self.obs["stereo_rgb"]).requires_grad_()
        self.obs["stereo_rgb"] = pixels
        student(self.obs).square().sum().backward()
        self.assertIsNotNone(pixels.grad)
        for frame in range(SutureStereoEnvCfg().stereo_history):
            self.assertGreater(float(pixels.grad[:, 6 * frame : 6 * frame + 3].abs().sum()), 0)
            self.assertGreater(float(pixels.grad[:, 6 * frame + 3 : 6 * frame + 6].abs().sum()), 0)

    def test_teacher_actor_checkpoint_is_compatible_with_distillation_teacher(self):
        actor = build_model(runner_config(StatePPORunnerCfg()), "actor", self.obs)
        teacher = build_model(runner_config(StereoDistillationRunnerCfg()), "teacher", self.obs)
        teacher.load_state_dict(actor.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(actor(self.obs), teacher(self.obs), rtol=0, atol=0)

    def test_distillation_targets_equal_bounded_executed_teacher_actions(self):
        cfg = runner_config(StereoDistillationRunnerCfg())
        student = build_model(cfg, "student", self.obs)
        teacher = build_model(cfg, "teacher", self.obs)
        storage = RolloutStorage("distillation", 2, 1, self.obs, [6], "cpu")
        alg = BoundedTeacherDistillation(student, teacher, storage, gradient_length=1)
        unbounded = torch.tensor([[-3.0, -1.0, -0.5, 0.5, 1.0, 3.0]]).repeat(2, 1)
        with patch.object(teacher, "forward", return_value=unbounded):
            actions = alg.act(self.obs)
        torch.testing.assert_close(alg.transition.privileged_actions, unbounded.clamp(-1, 1))
        self.assertEqual(actions.shape, (2, 6))

    def test_actual_distillation_load_initializes_teacher_then_resumes_student(self):
        cfg = runner_config(StereoDistillationRunnerCfg())

        def algorithm():
            student = build_model(cfg, "student", self.obs)
            teacher = build_model(cfg, "teacher", self.obs)
            storage = RolloutStorage("distillation", 2, 1, self.obs, [6], "cpu")
            return BoundedTeacherDistillation(student, teacher, storage, gradient_length=1)

        actor = build_model(runner_config(StatePPORunnerCfg()), "actor", self.obs)
        first = algorithm()
        # PPO initialization loads only the privileged teacher, never its
        # optimizer or iteration counter into the different student model.
        self.assertFalse(first.load({"actor_state_dict": actor.state_dict()}, None, strict=True))
        self.assertTrue(first.teacher_loaded)
        torch.testing.assert_close(first.teacher(self.obs), actor(self.obs), rtol=0, atol=0)
        first.optimizer.zero_grad()
        first.student(self.obs).square().mean().backward()
        first.optimizer.step()
        payload = first.save()
        self.assertTrue(payload["optimizer_state_dict"]["state"])

        resumed = algorithm()
        self.assertTrue(resumed.load(payload, None, strict=True))
        self.assertTrue(resumed.teacher_loaded)
        torch.testing.assert_close(resumed.student(self.obs), first.student(self.obs), rtol=0, atol=0)
        torch.testing.assert_close(resumed.teacher(self.obs), actor(self.obs), rtol=0, atol=0)
        expected_optimizer = payload["optimizer_state_dict"]
        actual_optimizer = resumed.optimizer.state_dict()
        self.assertEqual(actual_optimizer["param_groups"], expected_optimizer["param_groups"])
        for parameter, values in expected_optimizer["state"].items():
            for key, expected in values.items():
                torch.testing.assert_close(actual_optimizer["state"][parameter][key], expected, rtol=0, atol=0)

    def test_recording_camera_default_is_inside_source_support(self):
        cfg = SutureStereoEnvCfg()
        recording = load_recording()
        for camera in ("left", "right"):
            self.assertEqual(recording.camera_transform(camera, cfg.recording_frame).shape, (4, 4))

    def test_teacher_guidance_blends_only_executed_training_actions(self):
        cfg = runner_config(StereoDistillationRunnerCfg())
        student = build_model(cfg, "student", self.obs)
        teacher = build_model(cfg, "teacher", self.obs)
        storage = RolloutStorage("distillation", 2, 1, self.obs, [6], "cpu")
        alg = BoundedTeacherDistillation(student, teacher, storage, gradient_length=1)
        alg.configure_guidance(2, 4)
        student_action = torch.full((2, 6), -2.0)
        teacher_action = torch.full((2, 6), 2.0)
        for update, fraction in ((0, 1.0), (2, 1.0), (3, 0.75), (4, 0.5), (6, 0.0), (12, 0.0)):
            with self.subTest(update=update):
                alg.num_updates = update
                with patch.object(student, "forward", return_value=student_action):
                    with patch.object(teacher, "forward", return_value=teacher_action):
                        actual = alg.act(self.obs)
                expected = 2 * fraction - 1 if fraction else -2
                torch.testing.assert_close(actual, torch.full_like(actual, expected))
                torch.testing.assert_close(alg.transition.actions, actual)
                torch.testing.assert_close(alg.transition.privileged_actions, teacher_action.clamp(-1, 1))
        # Deployment accesses the ordinary student model directly. Guidance
        # cannot expose teacher channels or replace its prediction.
        alg.num_updates = 0
        with patch.object(teacher, "forward", side_effect=AssertionError("teacher used at inference")):
            with torch.no_grad():
                torch.testing.assert_close(alg.get_policy()(self.obs), student(self.obs))

    def test_teacher_guidance_trains_student_and_resumes_its_exact_schedule(self):
        cfg = runner_config(StereoDistillationRunnerCfg())

        def algorithm():
            student = build_model(cfg, "student", self.obs)
            teacher = build_model(cfg, "teacher", self.obs)
            storage = RolloutStorage("distillation", 2, 1, self.obs, [6], "cpu")
            return BoundedTeacherDistillation(student, teacher, storage, gradient_length=1)

        alg = algorithm()
        alg.configure_guidance(2, 4)
        before = {key: value.clone() for key, value in alg.student.state_dict().items()}
        teacher_before = {key: value.clone() for key, value in alg.teacher.state_dict().items()}
        with torch.inference_mode():
            action = alg.act(self.obs)
            torch.testing.assert_close(action, alg.teacher(self.obs).clamp(-1, 1))
            alg.process_env_step(self.obs, torch.zeros(2), torch.zeros(2, dtype=torch.long), {})
        losses = alg.update()
        self.assertEqual(losses["teacher_fraction"], 1.0)
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in alg.student.state_dict().items()))
        for key, value in alg.teacher.state_dict().items():
            torch.testing.assert_close(value, teacher_before[key], rtol=0, atol=0)
        alg.num_updates = 4
        payload = alg.save()
        resumed = algorithm()
        self.assertTrue(resumed.load(payload, None, strict=True))
        self.assertEqual(resumed.guidance_metadata(), alg.guidance_metadata())
        self.assertEqual(resumed.teacher_fraction, 0.5)
        fresh = algorithm()
        self.assertFalse(fresh.load(payload, {"student": True, "iteration": False}, strict=True))
        self.assertEqual(fresh.teacher_fraction, 0.0)
        self.assertEqual(fresh.num_updates, 0)

    def test_teacher_guidance_rejects_invalid_or_permanent_teacher_schedule(self):
        cfg = runner_config(StereoDistillationRunnerCfg())
        alg = BoundedTeacherDistillation(
            build_model(cfg, "student", self.obs),
            build_model(cfg, "teacher", self.obs),
            RolloutStorage("distillation", 2, 1, self.obs, [6], "cpu"),
            gradient_length=1,
        )
        for warmup, decay in ((1, 0), (-1, 4), (2, -1), (True, 2), (0, 1.5)):
            with self.subTest(warmup=warmup, decay=decay):
                with self.assertRaises(ValueError):
                    alg.configure_guidance(warmup, decay)


if __name__ == "__main__":
    unittest.main()
