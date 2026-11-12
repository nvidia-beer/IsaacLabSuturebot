"""CPU contracts for optional reference initialization; no synthetic physics claim."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from isaaclab_suturebot.checkpoints import configure_teacher_observations, validate_checkpoint
from isaaclab_suturebot.pretrain import (
    ACTION_SEMANTICS,
    collect_reference,
    discounted_returns,
    exploration_actions,
    fit_teacher,
    load_dataset,
    save_dataset,
    teacher_algorithm,
    validate_dataset,
)


def synthetic_dataset():
    rng = np.random.default_rng(42)
    count, worlds, steps = 128, 8, 16
    states = rng.normal(0, 0.2, (count, 43)).astype(np.float32)
    actions = np.tanh(states[:, :6]).astype(np.float32)
    episode_ids = np.tile(np.arange(worlds), steps)
    indices = np.repeat(np.arange(steps), worlds)
    rewards = np.full(count, 0.01, dtype=np.float32)
    rewards[-worlds:] = 1.0
    arrays = {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "returns": discounted_returns(rewards, episode_ids),
        "dones": indices == steps - 1,
        "episode_ids": episode_ids,
        "env_ids": episode_ids.copy(),
        "steps": indices,
    }
    metadata = {
        "schema_version": 1,
        "stage": "exit",
        "solver_fingerprint": "synthetic-test-source",
        "collection_method": "synthetic_contract_fixture",
        "physical_collection": False,
        "num_envs": worlds,
        "discount": 0.995,
        "runtime_identity": {"physical_configuration": {}, "assets": {}, "dependencies": {}, "hardware": {}},
        "episodes": [
            {
                "episode_id": i,
                "env_id": i,
                "steps": steps,
                "success": True,
                "failure": False,
                "timeout": False,
                "interaction_events": [],
            }
            for i in range(worlds)
        ],
    }
    return arrays, metadata


def synthetic_schema2():
    arrays, metadata = synthetic_dataset()
    arrays["executed_actions"] = np.clip(arrays["actions"] + 0.2, -1, 1).astype(np.float32)
    for episode in np.unique(arrays["episode_ids"]):
        rows = np.flatnonzero(arrays["episode_ids"] == episode)
        arrays["states"][rows[0], 30:36] = 0
        arrays["states"][rows[1:], 30:36] = arrays["executed_actions"][rows[:-1]]
    metadata.update(
        schema_version=2,
        reference="feedback",
        action_noise_std=0.2,
        action_noise_seed=42,
        action_semantics=ACTION_SEMANTICS.copy(),
    )
    return arrays, metadata


class ReferenceDatasetTests(unittest.TestCase):
    def test_exploration_is_seeded_bounded_and_preserves_clean_labels(self):
        labels = np.full((8, 6), 0.75, dtype=np.float32)
        original = labels.copy()
        first = exploration_actions(labels, noise_std=0.8, rng=np.random.default_rng(7))
        second = exploration_actions(labels, noise_std=0.8, rng=np.random.default_rng(7))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(labels, original)
        self.assertTrue(np.isfinite(first).all() and np.max(np.abs(first)) <= 1)
        self.assertTrue(np.any(first != labels) and np.any(first == 1))
        noiseless = exploration_actions(labels, noise_std=0, rng=np.random.default_rng(7))
        np.testing.assert_array_equal(noiseless, labels)
        self.assertFalse(np.shares_memory(noiseless, labels))

    def test_schema2_requires_separate_valid_execution_and_actual_history(self):
        arrays, metadata = synthetic_schema2()
        validate_dataset(arrays, metadata)
        for key, value in (("executed_actions", np.nan), ("executed_actions", 1.01), ("states", 0.99)):
            with self.subTest(key=key, value=value):
                modified = copy.deepcopy(arrays)
                if key == "states":
                    modified[key][8, 30] = value
                else:
                    modified[key].flat[0] = value
                with self.assertRaises(ValueError):
                    validate_dataset(modified, metadata)
        for change in ({"reference": "clock"}, {"action_noise_std": 0}, {"action_semantics": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_dataset(arrays, metadata | change)
        missing = arrays.copy()
        del missing["executed_actions"]
        with self.assertRaises(ValueError):
            validate_dataset(missing, metadata)

    def test_schema2_round_trip_preserves_distinct_labels_and_execution(self):
        arrays, metadata = synthetic_schema2()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schema2.npz"
            save_dataset(path, arrays, metadata)
            restored, provenance = load_dataset(path)
        self.assertEqual(provenance["schema_version"], 2)
        for name in ("actions", "executed_actions"):
            np.testing.assert_array_equal(restored[name], arrays[name])
        self.assertFalse(np.array_equal(restored["actions"], restored["executed_actions"]))

    def test_noisy_clock_request_fails_before_gate_or_workers(self):
        with patch("isaaclab_suturebot.scaling.validate_gate") as gate:
            with self.assertRaisesRegex(ValueError, "requires --reference feedback"):
                collect_reference("unused.npz", gate="unused.json", action_noise_std=0.1)
            gate.assert_not_called()

    def test_collector_routes_executed_actions_to_physics_rewards_and_history(self):
        """Fake workers check plumbing only; their outcomes are not physical evidence."""
        from isaaclab_suturebot.feedback_reference import FeedbackReferenceParameters

        class FakePool:
            def __init__(self):
                self.actions, self.resets = [], []
                self.ticks = np.zeros(8, dtype=int)

            def observe(self):
                return [
                    {"env_id": i, "diagnostics": {"physical_time_s": self.ticks[i] / 60, "interaction_events": []}}
                    for i in range(8)
                ]

            def geometry(self):
                return {"entry_position": [0, 0, 0], "exit_position": [1, 0, 0], "ready_pose": [0, 0, 0, 0, 0, 0, 1]}

            def step(self, actions):
                self.actions.append(actions.copy())
                self.ticks += 1
                return self.observe()

            def reset(self, ids):
                self.resets.append(ids.copy())
                self.ticks[ids] = 0
                observations = self.observe()
                return [observations[i] for i in ids]

        class FakeTask:
            tolerance = 0.001

            def __init__(self, *args, **kwargs):
                self.counts = np.zeros(8, dtype=int)
                self.executed = []

            def features(self, observations, previous):
                result = np.zeros((8, 43), dtype=np.float32)
                result[:, 30:36] = previous
                return result

            def update(self, observations, actions):
                self.executed.append(actions.copy())
                self.counts += 1
                done = self.counts >= 2
                return actions.sum(axis=1), done, {"success": done, "failure": np.zeros(8, dtype=bool)}

            def reset(self, ids):
                self.counts[ids] = 0

        class FakeFeedback:
            parameters = FeedbackReferenceParameters()

            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, observations):
                return np.full((len(observations), 6), 0.25, dtype=np.float32)

        pool, task = FakePool(), FakeTask()
        evidence = {"solver_fingerprint": "fake-unit-test", "runtime_identity": {"fixture": True}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plumbing.npz"
            with (
                patch("newton_solver_suturebot.parallel.ParallelSutureScenes") as pool_class,
                patch("isaaclab_suturebot.feedback_reference.FeedbackReferenceController", FakeFeedback),
                patch("isaaclab_suturebot.pretrain.TaskProgress", return_value=task),
                patch("isaaclab_suturebot.scaling.validate_gate", return_value=evidence),
            ):
                pool_class.return_value.__enter__.return_value = pool
                collect_reference(
                    path,
                    gate="unused",
                    reference="feedback",
                    action_noise_std=0.2,
                    episodes_per_env=2,
                    episode_seconds=1,
                    seed=17,
                    reset_position_noise_m=0,
                )
            arrays, metadata = load_dataset(path)
        np.testing.assert_array_equal(arrays["actions"], 0.25)
        self.assertFalse(np.array_equal(arrays["actions"], arrays["executed_actions"]))
        np.testing.assert_array_equal(arrays["executed_actions"], np.concatenate(pool.actions))
        np.testing.assert_array_equal(arrays["executed_actions"], np.concatenate(task.executed))
        np.testing.assert_array_equal(arrays["rewards"], arrays["executed_actions"].sum(axis=1))
        self.assertEqual(pool.resets, [list(range(8))])
        self.assertEqual(metadata["action_noise_seed"], 17)
        self.assertIn("feedback_reference.py", metadata["task_reference_source_sha256"])
        self.assertEqual(metadata["action_semantics"], ACTION_SEMANTICS)

    def test_discounted_returns_do_not_mix_interleaved_physical_worlds(self):
        result = discounted_returns([1, 10, 2, 20], [0, 1, 0, 1], gamma=0.5)
        np.testing.assert_array_equal(result, [2, 20, 2, 20])

    def test_bounded_finite_action_and_feature_contract_is_enforced(self):
        arrays, metadata = synthetic_dataset()
        for key, value in (("actions", 1.01), ("states", np.nan), ("rewards", np.inf)):
            with self.subTest(key=key):
                modified = copy.deepcopy(arrays)
                modified[key].flat[0] = value
                with self.assertRaises(ValueError):
                    validate_dataset(modified, metadata)

    def test_episode_boundaries_and_stored_returns_are_validated(self):
        arrays, metadata = synthetic_dataset()
        for key, index, value in (("dones", -1, False), ("steps", 0, 3), ("returns", 0, 999)):
            with self.subTest(key=key):
                modified = copy.deepcopy(arrays)
                modified[key][index] = value
                with self.assertRaises(ValueError):
                    validate_dataset(modified, metadata)

    def test_npz_is_self_contained_and_does_not_require_pickle_or_sidecar(self):
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.npz"
            save_dataset(path, arrays, metadata)
            path.with_suffix(".json").unlink()
            restored, restored_metadata = load_dataset(path)
        self.assertEqual(restored_metadata, metadata)
        for name in arrays:
            np.testing.assert_array_equal(restored[name], arrays[name])

    def test_failed_gate_prevents_physical_worker_creation(self):
        with patch("isaaclab_suturebot.scaling.validate_gate", side_effect=ValueError("failed gate")):
            with patch("newton_solver_suturebot.parallel.ParallelSutureScenes") as pool:
                with self.assertRaisesRegex(ValueError, "failed gate"):
                    collect_reference("unused.npz", gate="invalid.json", num_envs=8)
                pool.assert_not_called()


class ReferenceFittingTests(unittest.TestCase):
    def test_schema2_actor_loss_uses_clean_labels_not_noisy_execution(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        arrays, metadata = synthetic_schema2()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_dataset(root / "data.npz", arrays, metadata)
            report = fit_teacher(root / "data.npz", root / "fit", epochs=4, batch_size=64, fit_critic=False)
            payload = torch.load(root / "fit/model_final.pt", map_location="cpu", weights_only=False)
            algorithm, obs, _ = teacher_algorithm(arrays["states"])
            algorithm.load(payload, None, strict=True)
            with torch.no_grad():
                prediction = algorithm.actor(obs)
                label_mse = float(torch.nn.functional.mse_loss(prediction, torch.as_tensor(arrays["actions"])))
                execution_mse = float(
                    torch.nn.functional.mse_loss(prediction, torch.as_tensor(arrays["executed_actions"]))
                )
        self.assertAlmostEqual(report["bc_action_mse_after"], label_mse, places=8)
        self.assertGreater(execution_mse, label_mse + 0.01)
        self.assertEqual(report["behavior_cloning_label_semantics"], "clean_reference_labels")

    def test_masked_fitting_normalization_and_checkpoint_contract(self):
        from types import SimpleNamespace

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        arrays, metadata = synthetic_dataset()
        original = arrays["states"].copy()
        algorithm, obs, _ = teacher_algorithm(original, teacher_action_history=False)
        for group in ("policy", "critic"):
            self.assertTrue(torch.count_nonzero(obs[group][:, 30:36]) == 0)
        for model in (algorithm.actor, algorithm.critic):
            model.update_normalization(obs)
            self.assertTrue(torch.count_nonzero(model.state_dict()["obs_normalizer._mean"][:, 30:36]) == 0)
        np.testing.assert_array_equal(original, arrays["states"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_dataset(root / "data.npz", arrays, metadata)
            report = fit_teacher(root / "data.npz", root / "fit", epochs=2, batch_size=64, mask_action_history=True)
            self.assertFalse(report["teacher_action_history"])
            self.assertFalse(report["environment_configuration"]["teacher_action_history"])
            checkpoint = root / "fit/model_final.pt"
            restored = validate_checkpoint(
                checkpoint,
                stage="exit",
                controller="teacher",
                solver_fingerprint=metadata["solver_fingerprint"],
                teacher_action_history=False,
            )
            cfg = SimpleNamespace(teacher_action_history=True)
            configure_teacher_observations(cfg, restored)
            self.assertFalse(cfg.teacher_action_history)
            with self.assertRaisesRegex(ValueError, "contract differs"):
                validate_checkpoint(
                    checkpoint,
                    stage="exit",
                    controller="teacher",
                    solver_fingerprint=metadata["solver_fingerprint"],
                    teacher_action_history=True,
                )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            for key in ("actor_state_dict", "critic_state_dict"):
                self.assertTrue(torch.count_nonzero(payload[key]["obs_normalizer._mean"][:, 30:36]) == 0)

    def test_real_ppo_checkpoint_round_trip_and_bc_improvement(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "synthetic.npz"
            save_dataset(dataset, arrays, metadata)
            report = fit_teacher(dataset, root / "fit", epochs=24, batch_size=64, fit_critic=True)
            self.assertLess(report["bc_action_mse_after"], report["bc_action_mse_before"] * 0.3)
            checkpoint = root / "fit/model_final.pt"
            validated = validate_checkpoint(
                checkpoint,
                stage="exit",
                controller="teacher",
                solver_fingerprint=metadata["solver_fingerprint"],
                runtime_identity=metadata["runtime_identity"],
            )
            self.assertEqual(validated["ppo_updates"], 0)
            self.assertIsNone(validated["evaluation_success_rate"])
            self.assertFalse(validated["demonstration_provenance"]["physical_collection"])
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertTrue(payload["optimizer_state_dict"]["state"])
            restored, obs, _ = teacher_algorithm(arrays["states"], seed=99)
            self.assertTrue(restored.load(payload, None, strict=True))
            with torch.no_grad():
                prediction = restored.actor(obs)
                loss = float(torch.nn.functional.mse_loss(prediction, torch.as_tensor(arrays["actions"])))
            self.assertAlmostEqual(loss, report["bc_action_mse_after"], places=8)
            self.assertTrue(torch.isfinite(restored.critic(obs)).all())
            self.assertEqual(payload["iter"], 0)


if __name__ == "__main__":
    unittest.main()
