"""CPU contracts for optional reference initialization; no synthetic physics claim."""

from __future__ import annotations

import copy
import hashlib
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
    initial_action_weights,
    load_dataset,
    main,
    save_dataset,
    teacher_algorithm,
    validate_dataset,
    weighted_action_mse,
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
                    {
                        "env_id": i,
                        "needle_velocity": np.array([0.003, 0.004, 0, 0, 0, self.ticks[i] + i]),
                        "diagnostics": {
                            "physical_time_s": self.ticks[i] / 60,
                            "interaction_events": [],
                            "engaged_track_length_m": self.ticks[i] * 1e-6,
                            "status": "outside",
                        },
                    }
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
                return (
                    actions.sum(axis=1),
                    done,
                    {
                        "success": done,
                        "failure": np.zeros(8, dtype=bool),
                        "extraction_clearance_lower_bound_m": 1e-5 * (np.arange(8) + self.counts),
                    },
                )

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
        self.assertIn("terminal_evidence.py", metadata["task_reference_source_sha256"])
        self.assertIsNone(metadata["extraction_success_requirements"]["angular_speed_rad_s"])
        self.assertIsNone(metadata["extraction_success_requirements"]["dwell_time_s"])
        for episode in metadata["episodes"]:
            self.assertEqual(
                episode["terminal_evidence"],
                {
                    "linear_speed_m_s": 0.005,
                    "angular_speed_rad_s": 2 + episode["env_id"],
                    "extraction_clearance_lower_bound_m": 1e-5 * (2 + episode["env_id"]),
                    "engaged_track_length_m": 2e-6,
                    "status": "outside",
                },
            )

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


class ReferenceOutputProtectionTests(unittest.TestCase):
    def test_fit_rejects_existing_weights_or_metadata_before_loading_data(self):
        for artifact in ("run.json", "model_final.pt", "model_25.pt"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "selected"
                output.mkdir()
                original = b"selected original artifact"
                (output / artifact).write_bytes(original)
                with (
                    patch("isaaclab_suturebot.pretrain.load_dataset") as load,
                    patch("isaaclab_suturebot.pretrain.teacher_algorithm") as algorithm,
                    self.assertRaisesRegex(ValueError, "new --output directory"),
                ):
                    fit_teacher("nonexistent.npz", output)
                load.assert_not_called()
                algorithm.assert_not_called()
                self.assertEqual((output / artifact).read_bytes(), original)
                self.assertEqual([p.name for p in output.iterdir()], [artifact])

    def test_collection_rejects_either_existing_dataset_artifact_before_physics(self):
        for suffix in (".npz", ".json"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "preserved.npz"
                occupied = path.with_suffix(suffix)
                occupied.write_bytes(b"existing dataset or provenance")
                with (
                    patch("isaaclab_suturebot.scaling.validate_gate") as gate,
                    patch("newton_solver_suturebot.parallel.ParallelSutureScenes") as pool,
                    self.assertRaisesRegex(ValueError, "new --dataset path"),
                ):
                    collect_reference(path, gate="unused.json")
                gate.assert_not_called()
                pool.assert_not_called()
                self.assertEqual(occupied.read_bytes(), b"existing dataset or provenance")
                self.assertEqual(list(Path(directory).iterdir()), [occupied])

    def test_save_preserves_either_existing_artifact_and_does_not_create_its_partner(self):
        arrays, metadata = synthetic_dataset()
        for suffix in (".npz", ".json"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "preserved.npz"
                occupied = path.with_suffix(suffix)
                occupied.write_bytes(b"immutable existing result")
                with self.assertRaisesRegex(ValueError, "already exists"):
                    save_dataset(path, arrays, metadata)
                self.assertEqual(occupied.read_bytes(), b"immutable existing result")
                self.assertEqual(list(Path(directory).iterdir()), [occupied])

    def test_dataset_suffix_cannot_alias_its_metadata_path(self):
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            with self.assertRaisesRegex(ValueError, r"end in .npz"):
                save_dataset(path, arrays, metadata)
            self.assertFalse(path.exists())

    def test_save_cleans_own_partial_file_after_a_late_sidecar_collision(self):
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"

            def late_collision(*args):
                validate_dataset(*args)
                path.with_suffix(".json").write_bytes(b"concurrent result")

            with (
                patch("isaaclab_suturebot.pretrain.validate_dataset", side_effect=late_collision),
                self.assertRaises(FileExistsError),
            ):
                save_dataset(path, arrays, metadata)
            self.assertFalse(path.exists())
            self.assertEqual(path.with_suffix(".json").read_bytes(), b"concurrent result")

    def test_save_removes_only_its_own_incomplete_artifacts_on_serialization_failure(self):
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            sibling = path.parent / "previous.npz"
            sibling.write_bytes(b"previous data")
            with (
                patch("isaaclab_suturebot.pretrain.np.savez_compressed", side_effect=RuntimeError("encoder failed")),
                self.assertRaisesRegex(RuntimeError, "encoder failed"),
            ):
                save_dataset(path, arrays, metadata)
            self.assertEqual(list(path.parent.iterdir()), [sibling])
            self.assertEqual(sibling.read_bytes(), b"previous data")

    def test_combined_cli_checks_fit_output_before_collecting_a_new_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            (output / "run.json").write_bytes(b"existing metadata")
            with (
                patch("sys.argv", ["pretrain", "--output", str(output)]),
                patch("isaaclab_suturebot.pretrain.collect_reference") as collect,
                patch("isaaclab_suturebot.pretrain.fit_teacher") as fit,
                self.assertRaisesRegex(ValueError, "new --output directory"),
            ):
                main()
            collect.assert_not_called()
            fit.assert_not_called()
            self.assertEqual((output / "run.json").read_bytes(), b"existing metadata")


class ReferenceFittingTests(unittest.TestCase):
    def test_initial_action_std_changes_exploration_without_changing_actor_means(self):
        arrays, _ = synthetic_dataset()
        default, obs, _ = teacher_algorithm(arrays["states"])
        low_noise, _, configuration = teacher_algorithm(arrays["states"], initial_action_std=0.05)
        with torch.no_grad():
            torch.testing.assert_close(default.actor(obs), low_noise.actor(obs), rtol=0, atol=0)
        torch.testing.assert_close(low_noise.actor.distribution.log_std_param.exp(), torch.full((6,), 0.05))
        self.assertEqual(configuration["actor"]["distribution_cfg"]["init_std"], 0.05)
        for value in (0.049, 0.301, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                teacher_algorithm(arrays["states"], initial_action_std=value)

    def test_initial_weights_follow_episode_steps_and_normalize_by_weight_sum(self):
        weights = initial_action_weights(np.array([0, 0, 1, 1, 2, 2]), initial_steps=2, initial_weight=10)
        np.testing.assert_array_equal(weights, [10, 10, 10, 10, 1, 1])
        prediction = torch.tensor([[1.0] * 6, [3.0] * 6], requires_grad=True)
        labels = torch.zeros_like(prediction)
        weight = torch.tensor([10.0, 1.0])
        loss = weighted_action_mse(prediction, labels, weight)
        self.assertAlmostEqual(float(loss.detach()), 19 / 11, places=6)
        torch.testing.assert_close(loss, weighted_action_mse(prediction, labels, weight * 7))
        loss.backward()
        torch.testing.assert_close(prediction.grad[0], torch.full((6,), 20 / 66))
        torch.testing.assert_close(prediction.grad[1], torch.full((6,), 6 / 66))
        uniform = torch.full_like(prediction, 2)
        self.assertEqual(float(weighted_action_mse(uniform, labels, weight)), 4)

    def test_initial_weight_options_reject_invalid_or_unrepresentable_values(self):
        for steps in (-1, 1.5, True):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                initial_action_weights(np.array([0, 1]), initial_steps=steps)
        for weight in (0, -1, np.nan, np.inf, 1e40, 1e-50):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                initial_action_weights(np.array([0, 1]), initial_weight=weight)

    def test_weighted_fit_reports_unweighted_partition_metrics_and_separate_source_hashes(self):
        import isaaclab_suturebot.pretrain as pretrain

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        arrays, metadata = synthetic_schema2()
        metadata["task_reference_source_sha256"] = {"pretrain.py": "old-collection-source"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_dataset(root / "data.npz", arrays, metadata)
            report = fit_teacher(
                root / "data.npz", root / "fit", epochs=2, batch_size=64, initial_steps=5, initial_weight=10
            )
            payload = torch.load(root / "fit/model_final.pt", map_location="cpu", weights_only=False)
            algorithm, obs, _ = teacher_algorithm(arrays["states"])
            algorithm.load(payload, None, strict=True)
            with torch.no_grad():
                error = (algorithm.actor(obs) - torch.as_tensor(arrays["actions"])).square().mean(dim=-1)
            initial = arrays["steps"] < 5
            expected_weighted = float((10 * error[initial].sum() + error[~initial].sum()) / (10 * 40 + 88))
        self.assertAlmostEqual(report["bc_action_mse_after"], float(error.mean()), places=8)
        self.assertAlmostEqual(report["bc_weighted_action_mse_after"], expected_weighted, places=8)
        self.assertAlmostEqual(report["bc_initial_action_mse_after"], float(error[initial].mean()), places=8)
        self.assertAlmostEqual(report["bc_remaining_action_mse_after"], float(error[~initial].mean()), places=8)
        self.assertEqual(report["initial_transition_count"], 40)
        self.assertEqual(report["remaining_transition_count"], 88)
        self.assertEqual(report["initial_steps"], 5)
        self.assertEqual(report["initial_weight"], 10)
        self.assertEqual(report["demonstration_provenance"], metadata)
        self.assertEqual(
            report["environment_configuration"]["task_reference_source_sha256"]["pretrain.py"], "old-collection-source"
        )
        for name in ("pretrain.py", "tasks/agents.py", "augmentation.py"):
            expected = hashlib.sha256(Path(pretrain.__file__).parent.joinpath(name).read_bytes()).hexdigest()
            self.assertEqual(report["fitting_source_sha256"][name], expected)
        self.assertIn("weighted_action_mse", report["loss_history"][0])

    def test_velocity_dropout_fitting_keeps_real_critic_targets_and_reports_real_state_mse(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        arrays, metadata = synthetic_schema2()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data.npz"
            save_dataset(dataset, arrays, metadata)
            original_dataset = dataset.read_bytes()
            baseline = fit_teacher(dataset, root / "baseline", epochs=1, batch_size=128)
            report = fit_teacher(dataset, root / "dropout", epochs=1, batch_size=128, velocity_dropout_probability=1)
            self.assertEqual(dataset.read_bytes(), original_dataset)
            payload = torch.load(root / "dropout/model_final.pt", map_location="cpu", weights_only=False)
            algorithm, obs, _ = teacher_algorithm(arrays["states"])
            algorithm.load(payload, None, strict=True)
            with torch.no_grad():
                actual_mse = float(
                    torch.nn.functional.mse_loss(algorithm.actor(obs), torch.as_tensor(arrays["actions"]))
                )
        self.assertEqual(baseline["loss_history"][0]["return_mse"], report["loss_history"][0]["return_mse"])
        self.assertNotEqual(baseline["loss_history"][0]["action_mse"], report["loss_history"][0]["action_mse"])
        self.assertAlmostEqual(report["bc_action_mse_after"], actual_mse, places=8)
        self.assertEqual(report["velocity_dropout_probability"], 1)
        self.assertEqual(report["actor_observation_augmentation"]["raw_state_columns"], list(range(7, 13)))
        self.assertEqual(report["demonstration_provenance"], metadata)
        self.assertIn("without fitting augmentation", report["bc_metric_observations"])

    def test_fitting_rejects_velocity_dropout_before_models_for_legacy_clock_labels(self):
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "data.npz"
            save_dataset(dataset, arrays, metadata)
            with patch("isaaclab_suturebot.pretrain.teacher_algorithm") as construct:
                with self.assertRaises(ValueError):
                    fit_teacher(dataset, Path(directory) / "fit", velocity_dropout_probability=0.5)
                construct.assert_not_called()

    def test_default_weight_is_unchanged_and_critic_loss_remains_unweighted(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        arrays, metadata = synthetic_dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_dataset(root / "data.npz", arrays, metadata)
            reports, payloads = [], []
            for index, options in enumerate(
                ({}, {"initial_steps": 0, "initial_weight": 10}, {"initial_steps": 5, "initial_weight": 10})
            ):
                output = root / str(index)
                reports.append(fit_teacher(root / "data.npz", output, epochs=1, batch_size=128, **options))
                payloads.append(torch.load(output / "model_final.pt", map_location="cpu", weights_only=False))
        # The default branch uses the original F.mse_loss expression exactly.
        for name in ("actor_state_dict", "critic_state_dict"):
            for key, tensor in payloads[0][name].items():
                torch.testing.assert_close(tensor, payloads[1][name][key], rtol=0, atol=0)
        self.assertEqual(reports[0]["initial_steps"], 30)
        self.assertEqual(reports[0]["initial_weight"], 1)
        self.assertIsNone(reports[0]["bc_remaining_action_mse_after"])
        self.assertIsNone(reports[1]["bc_initial_action_mse_after"])
        # One full-dataset batch sees identical critic predictions/returns before
        # the first update, even though the third fit weights its actor errors.
        self.assertEqual(reports[0]["loss_history"][0]["return_mse"], reports[2]["loss_history"][0]["return_mse"])
        self.assertNotEqual(
            reports[2]["loss_history"][0]["action_mse"], reports[2]["loss_history"][0]["weighted_action_mse"]
        )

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
            report = fit_teacher(
                dataset, root / "fit", epochs=24, batch_size=64, fit_critic=True, initial_action_std=0.05
            )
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
            self.assertEqual(report["initial_action_std"], 0.05)
            torch.testing.assert_close(restored.actor.distribution.log_std_param.exp(), torch.full((6,), 0.05))
            with torch.no_grad():
                prediction = restored.actor(obs)
                loss = float(torch.nn.functional.mse_loss(prediction, torch.as_tensor(arrays["actions"])))
            self.assertAlmostEqual(loss, report["bc_action_mse_after"], places=8)
            self.assertTrue(torch.isfinite(restored.critic(obs)).all())
            self.assertEqual(payload["iter"], 0)


if __name__ == "__main__":
    unittest.main()
