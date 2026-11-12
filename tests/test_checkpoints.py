"""Task identity must be checked before loading a policy into a live simulation."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from isaaclab_suturebot.checkpoints import (
    checkpoint_metadata,
    stereo_observation_metadata,
    validate_checkpoint,
    validate_student_camera,
)


class CheckpointIdentityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "model.pt"
        self.metadata = {
            "mode": "teacher",
            "stage": "approach",
            "solver_fingerprint": "current-source-digest",
            "training_completed": True,
            "camera_source": "auto",
            "runtime_identity": {
                "physical_configuration": {"substeps": 2, "entry_xy": [0.030, -0.040]},
                "assets": {"sha256": "current-mesh-digest"},
                "dependencies": {"newton": "1.8.0"},
                "hardware": {"gpu_uuid": "training-gpu"},
            },
        }

    def save(self, metadata=None, *, sidecar=None, payload=None):
        if payload is None:
            metadata = self.metadata if metadata is None else metadata
            payload = {"infos": metadata}
            keys = (
                ("actor_state_dict",)
                if metadata["mode"] == "teacher"
                else (
                    "student_state_dict",
                    "teacher_state_dict",
                )
            )
            payload.update({key: {"weight": torch.tensor([1.0])} for key in keys})
        torch.save(payload, self.path)
        if sidecar is not None:
            (self.root / "run.json").write_text(json.dumps(sidecar))

    def validate(self, **kwargs):
        options = {
            "stage": "approach",
            "controller": "teacher",
            "solver_fingerprint": "current-source-digest",
        }
        options.update(kwargs)
        return validate_checkpoint(self.path, **options)

    def expected(self, *, metadata_source="embedded_infos", iteration=None):
        return {
            **self.metadata,
            "validated_checkpoint_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "validated_checkpoint_filename": self.path.name,
            "validated_replay_distillation_payload": False,
            "validated_checkpoint_training": {
                "metadata_source": metadata_source,
                "iteration_index_zero_based": iteration,
                "completed_updates": None,
                "completed_updates_source": None,
                "teacher_guidance": None,
            },
        }

    def test_periodic_checkpoint_training_progress_comes_from_payload_not_later_sidecar(self):
        selected_guidance = {"schema_version": 1, "completed_updates": 51, "teacher_fraction": 0.703125}
        later_run = {
            **self.metadata,
            "mode": "student",
            "iterations_completed_this_run": 192,
            "teacher_guidance": {"schema_version": 1, "completed_updates": 192, "teacher_fraction": 0.0},
            "validated_checkpoint_training": {"completed_updates": 192},
        }
        self.save(
            payload={
                "infos": None,
                "student_state_dict": {},
                "teacher_state_dict": {},
                "iter": 50,
                "teacher_guidance": selected_guidance,
            },
            sidecar=later_run,
        )
        result = self.validate(controller="student")
        selected = result["validated_checkpoint_training"]
        self.assertEqual(selected["metadata_source"], "sidecar_run_json")
        self.assertEqual(selected["iteration_index_zero_based"], 50)
        self.assertEqual(selected["completed_updates"], 51)
        self.assertEqual(selected["completed_updates_source"], "payload.teacher_guidance.completed_updates")
        self.assertEqual(selected["teacher_guidance"], selected_guidance)
        self.assertEqual(result["iterations_completed_this_run"], 192)
        self.assertEqual(result["teacher_guidance"]["completed_updates"], 192)
        self.assertEqual(json.loads((self.root / "run.json").read_text()), later_run)

    def test_final_student_summary_identifies_embedded_metadata_and_actual_guidance(self):
        guidance = {"schema_version": 1, "completed_updates": 192, "teacher_fraction": 0.0}
        self.save(
            payload={
                "infos": {**self.metadata, "mode": "student", "teacher_guidance": guidance},
                "student_state_dict": {},
                "teacher_state_dict": {},
                "iter": 191,
                "teacher_guidance": guidance,
            }
        )
        selected = self.validate(controller="student")["validated_checkpoint_training"]
        self.assertEqual(selected["metadata_source"], "embedded_infos")
        self.assertEqual(selected["iteration_index_zero_based"], 191)
        self.assertEqual(selected["completed_updates"], 192)
        self.assertEqual(selected["teacher_guidance"], guidance)

    def test_ppo_iteration_label_does_not_invent_a_completed_update_count(self):
        for iteration in (0, 125):
            with self.subTest(iteration=iteration):
                self.save(
                    payload={"infos": None, "actor_state_dict": {}, "iter": iteration},
                    sidecar={**self.metadata, "iterations_completed_this_run": 256},
                )
                selected = self.validate()["validated_checkpoint_training"]
                self.assertEqual(selected["iteration_index_zero_based"], iteration)
                self.assertIsNone(selected["completed_updates"])
                self.assertIsNone(selected["completed_updates_source"])

    def test_invalid_payload_training_counters_cannot_be_reported_as_validated_facts(self):
        for field in ("iter", "completed_updates"):
            for invalid in (True, -1, 1.5, "51"):
                with self.subTest(field=field, invalid=invalid):
                    payload = {"infos": self.metadata, "actor_state_dict": {}}
                    if field == "iter":
                        payload[field] = invalid
                    else:
                        payload["teacher_guidance"] = {field: invalid}
                    self.save(payload=payload)
                    with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                        self.validate()

    def test_replay_payload_marker_is_detected_even_when_metadata_omits_or_denies_it(self):
        for marker in ({"schema_version": 1}, None):
            with self.subTest(marker=marker):
                self.save(
                    payload={
                        "infos": {**self.metadata, "mode": "student", "validated_replay_distillation_payload": False},
                        "student_state_dict": {},
                        "teacher_state_dict": {},
                        "replay_distillation": marker,
                    }
                )
                self.assertTrue(self.validate(controller="student")["validated_replay_distillation_payload"])

    def test_matching_teacher_returns_provenance(self):
        self.save()
        self.assertEqual(self.validate(), self.expected())

    def test_exact_selected_weight_file_is_hashed_without_mutating_stored_metadata(self):
        self.save()
        first = self.validate()
        self.assertEqual(first["validated_checkpoint_filename"], "model.pt")
        stored = torch.load(self.path, map_location="cpu", weights_only=False)
        self.assertNotIn("validated_checkpoint_sha256", stored["infos"])
        stored["actor_state_dict"]["weight"] += 1
        self.save(payload=stored)
        second = self.validate()
        self.assertNotEqual(first["validated_checkpoint_sha256"], second["validated_checkpoint_sha256"])
        self.assertEqual(second["validated_checkpoint_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_teacher_may_initialize_student_of_same_stage(self):
        self.save()
        self.assertEqual(self.validate(controller="student")["mode"], "teacher")

    def test_matching_student_may_resume_and_be_evaluated(self):
        self.save({**self.metadata, "mode": "student"})
        for controller in ("student", "student_evaluation"):
            with self.subTest(controller=controller):
                self.assertEqual(self.validate(controller=controller)["mode"], "student")

    def test_teacher_cannot_be_reported_as_distilled_student(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "distilled student"):
            self.validate(controller="student_evaluation")

    def test_student_cannot_be_loaded_as_privileged_teacher(self):
        self.save({**self.metadata, "mode": "student"})
        with self.assertRaisesRegex(ValueError, "state teacher"):
            self.validate()

    def test_stage_mismatch_rejected_for_training_and_evaluation(self):
        for mode, controller in (
            ("teacher", "teacher"),
            ("teacher", "student"),
            ("student", "student"),
            ("student", "student_evaluation"),
        ):
            with self.subTest(mode=mode, controller=controller):
                self.save({**self.metadata, "mode": mode, "stage": "insert"})
                with self.assertRaisesRegex(ValueError, "stage"):
                    self.validate(controller=controller)

    def test_explicit_teacher_stage_transfer_is_allowed(self):
        self.save({**self.metadata, "stage": "insert"})
        self.assertEqual(self.validate(stage="exit", allow_stage_transfer=True)["stage"], "insert")

    def test_stage_transfer_does_not_authorize_different_physics_sources(self):
        self.save({**self.metadata, "stage": "insert", "solver_fingerprint": "old-source"})
        with self.assertRaisesRegex(ValueError, "physics sources"):
            self.validate(stage="exit", allow_stage_transfer=True)

    def test_source_hash_is_required_and_must_match_exactly(self):
        for fingerprint in (None, "", "other-source", 1):
            with self.subTest(fingerprint=fingerprint):
                self.save({**self.metadata, "solver_fingerprint": fingerprint})
                with self.assertRaisesRegex(ValueError, "physics sources"):
                    self.validate()

    def test_periodic_runner_checkpoint_can_use_adjacent_run_metadata(self):
        self.save(payload={"infos": None, "actor_state_dict": {}}, sidecar=self.metadata)
        self.assertEqual(self.validate(), self.expected(metadata_source="sidecar_run_json"))

    def test_missing_embedded_and_sidecar_metadata_is_rejected(self):
        self.save(payload={"infos": None, "actor_state_dict": {}})
        with self.assertRaisesRegex(ValueError, "lacks task metadata"):
            self.validate()

    def test_embedded_metadata_wins_over_reused_directory_sidecar(self):
        self.save(sidecar={**self.metadata, "stage": "extract", "mode": "student"})
        self.assertEqual(self.validate(), self.expected())

    def test_invalid_embedded_stage_is_not_repaired_by_valid_sidecar(self):
        self.save({**self.metadata, "stage": "pickup"}, sidecar=self.metadata)
        with self.assertRaisesRegex(ValueError, "curriculum stage"):
            checkpoint_metadata(self.path)

    def test_unknown_policy_type_is_rejected(self):
        self.save({**self.metadata, "mode": "reference"})
        with self.assertRaisesRegex(ValueError, "policy type"):
            self.validate()

    def test_malformed_torch_payload_is_reported_as_invalid_checkpoint(self):
        self.save(payload=["not a runner checkpoint"])
        with self.assertRaises(ValueError):
            checkpoint_metadata(self.path)

    def test_malformed_sidecar_is_reported_as_invalid_checkpoint(self):
        self.save(payload={"infos": None}, sidecar=["not metadata"])
        with self.assertRaises(ValueError):
            checkpoint_metadata(self.path)

    def test_unknown_controller_cannot_bypass_type_validation(self):
        self.save({**self.metadata, "mode": "student"})
        with self.assertRaises(ValueError):
            self.validate(controller="typo_teacher")

    def test_unknown_requested_stage_cannot_bypass_stage_validation(self):
        self.save()
        with self.assertRaises(ValueError):
            self.validate(stage="pickup", allow_stage_transfer=True)

    def test_partial_embedded_metadata_cannot_borrow_stage_from_sidecar(self):
        self.save(payload={"infos": {"mode": "student"}}, sidecar=self.metadata)
        with self.assertRaisesRegex(ValueError, "curriculum stage"):
            self.validate()

    def test_declared_student_must_contain_student_and_teacher_weights(self):
        self.save(payload={"infos": {**self.metadata, "mode": "student"}, "actor_state_dict": {}})
        with self.assertRaisesRegex(ValueError, "model payload"):
            self.validate(controller="student_evaluation")

    def test_student_cannot_contain_actor_key_that_changes_rsl_load_semantics(self):
        self.save(
            payload={
                "infos": {**self.metadata, "mode": "student"},
                "student_state_dict": {},
                "teacher_state_dict": {},
                "actor_state_dict": {},
            }
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.validate(controller="student")

    def test_teacher_rejects_competing_distillation_keys_even_when_empty(self):
        for key in ("student_state_dict", "teacher_state_dict"):
            for value in (None, {}, {"weight": torch.tensor([2.0])}):
                for controller in ("teacher", "student"):
                    with self.subTest(key=key, value=value, controller=controller):
                        self.save(
                            payload={
                                "infos": self.metadata,
                                "actor_state_dict": {"weight": torch.tensor([1.0])},
                                key: value,
                            }
                        )
                        with self.assertRaisesRegex(ValueError, "ambiguous"):
                            self.validate(controller=controller)

    def test_ordinary_ppo_teacher_retains_critic_and_optimizer_payloads(self):
        self.save(
            payload={
                "infos": self.metadata,
                "actor_state_dict": {"weight": torch.tensor([1.0])},
                "critic_state_dict": {"weight": torch.tensor([2.0])},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "iter": 128,
            }
        )
        for controller in ("teacher", "student"):
            with self.subTest(controller=controller):
                self.assertEqual(self.validate(controller=controller), self.expected(iteration=128))

    def test_student_stage_transfer_is_rejected_even_when_flag_is_true(self):
        self.save({**self.metadata, "mode": "student", "stage": "insert"})
        with self.assertRaisesRegex(ValueError, "Only a state teacher"):
            self.validate(controller="student", stage="exit", allow_stage_transfer=True)

    def test_missing_runtime_provenance_is_rejected_when_active_runtime_provided(self):
        self.save({**self.metadata, "runtime_identity": None})
        with self.assertRaisesRegex(ValueError, "runtime provenance"):
            self.validate(runtime_identity=self.metadata["runtime_identity"])

    def test_different_physical_config_asset_or_dependency_rejected(self):
        self.save()
        for field in ("physical_configuration", "assets", "dependencies"):
            with self.subTest(field=field):
                different = copy.deepcopy(self.metadata["runtime_identity"])
                different[field]["changed"] = True
                with self.assertRaisesRegex(ValueError, field):
                    self.validate(runtime_identity=different)

    def test_runtime_identity_requires_all_physical_fields(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "physical_configuration"):
            self.validate(runtime_identity={})

    def test_new_hardware_is_allowed_after_its_own_physics_gate(self):
        self.save()
        current = copy.deepcopy(self.metadata["runtime_identity"])
        current["hardware"]["gpu_uuid"] = "evaluation-gpu"
        self.assertEqual(self.validate(runtime_identity=current), self.expected())

    def test_student_camera_source_must_match_for_resume_and_evaluation(self):
        self.save({**self.metadata, "mode": "student"})
        for controller in ("student", "student_evaluation"):
            with self.subTest(controller=controller):
                with self.assertRaisesRegex(ValueError, "camera source differs"):
                    self.validate(controller=controller, camera_source="recording")
                self.assertEqual(self.validate(controller=controller, camera_source="auto")["mode"], "student")

    def test_privileged_teacher_can_initialize_student_with_another_camera(self):
        self.save()
        self.assertEqual(self.validate(controller="student", camera_source="recording")["mode"], "teacher")

    def test_student_input_contract_must_match_for_resume_and_evaluation(self):
        self.save({**self.metadata, "mode": "student", "student_inputs": "stereo"})
        for controller in ("student", "student_evaluation"):
            with self.subTest(controller=controller):
                self.validate(controller=controller, student_inputs="stereo")
                with self.assertRaisesRegex(ValueError, "input contract differs"):
                    self.validate(controller=controller, student_inputs="stereo-command")

    def test_old_command_student_contract_is_inferred_from_recorded_runner_groups(self):
        self.save(
            {
                **self.metadata,
                "mode": "student",
                "runner_configuration": {"obs_groups": {"student": ["stereo_rgb", "proprioception"]}},
            }
        )
        self.validate(controller="student", student_inputs="stereo-command")
        with self.assertRaisesRegex(ValueError, "input contract differs"):
            self.validate(controller="student_evaluation", student_inputs="stereo")

    def test_missing_student_input_metadata_cannot_be_assumed_to_be_stereo_only(self):
        self.save({**self.metadata, "mode": "student"})
        with self.assertRaisesRegex(ValueError, "lacks an input contract"):
            self.validate(controller="student", student_inputs="stereo")

    def test_explicit_stereo_claim_cannot_override_recorded_command_inputs(self):
        self.save(
            {
                **self.metadata,
                "mode": "student",
                "student_inputs": "stereo",
                "runner_configuration": {"obs_groups": {"student": ["stereo_rgb", "proprioception"]}},
            }
        )
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.validate(controller="student_evaluation", student_inputs="stereo")

    def test_teacher_can_initialize_either_student_input_variant(self):
        self.save()
        for inputs in ("stereo", "stereo-command"):
            with self.subTest(inputs=inputs):
                self.validate(controller="student", student_inputs=inputs)


class CameraCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.raw_camera = {
            "camera_order": ["left", "right"],
            "width": 96,
            "height": 72,
            "optical_convention": "opengl",
            "poses_camera_to_world_xyzw": [[0, 0, 0, 0, 0, 0, 1], [0.006, 0, 0, 0, 0, 0, 1]],
            "intrinsics": [[[100, 0, 48], [0, 100, 36], [0, 0, 1]]] * 2,
            "opencv_distortion": [[0] * 12, [0] * 12],
            "world_from_recording": None,
        }
        self.actual = stereo_observation_metadata(self.raw_camera, 2)
        self.metadata = {
            "mode": "student",
            "camera_source": "auto",
            "camera": copy.deepcopy(self.actual),
            "environment_configuration": {"stereo_history": 2},
        }

    def test_identical_numerical_camera_and_history_are_accepted(self):
        validate_student_camera(self.metadata, self.actual)

    def test_same_source_name_cannot_mask_changed_camera_matrices(self):
        for key in ("poses_camera_to_world_xyzw", "intrinsics", "opencv_distortion"):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.actual)
                if key == "intrinsics":
                    changed[key][0][0][0] += 1.0
                else:
                    changed[key][0][0] += 0.001
                with self.assertRaisesRegex(ValueError, key):
                    validate_student_camera(self.metadata, changed)

    def test_reordered_eyes_and_reordered_history_are_rejected(self):
        for key in ("camera_order", "poses_camera_to_world_xyzw", "observation_channel_order"):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.actual)
                changed[key].reverse()
                with self.assertRaisesRegex(ValueError, key):
                    validate_student_camera(self.metadata, changed)

    def test_changed_resolution_history_and_preprocessing_are_rejected(self):
        for key, value in (("width", 192), ("stereo_history", 1), ("pixel_scale", 1), ("observation_dtype", "uint8")):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, key):
                    validate_student_camera(self.metadata, {**self.actual, key: value})

    def test_changed_recording_to_phantom_transform_is_rejected(self):
        changed = {**self.actual, "world_from_recording": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
        with self.assertRaisesRegex(ValueError, "world_from_recording"):
            validate_student_camera(self.metadata, changed)

    def test_old_camera_metadata_infers_one_frame_and_original_rgb_convention(self):
        old = copy.deepcopy(self.raw_camera)
        old.pop("camera_order")
        metadata = {"mode": "student", "camera": old}
        validate_student_camera(metadata, stereo_observation_metadata(self.raw_camera, 1))
        with self.assertRaisesRegex(ValueError, "stereo_history"):
            validate_student_camera(metadata, self.actual)

    def test_teacher_can_initialize_a_student_without_any_camera_contract(self):
        validate_student_camera({"mode": "teacher"}, self.actual)

    def test_student_requires_actual_numerical_calibration_not_only_source_name(self):
        with self.assertRaisesRegex(ValueError, "numerical camera"):
            validate_student_camera({"mode": "student", "camera_source": "auto"}, self.actual)


class CameraConfigurationTests(unittest.TestCase):
    def config(self):
        from types import SimpleNamespace

        return SimpleNamespace(image_width=192, image_height=144, stereo_history=2, camera_distance_scale=0.65)

    def test_teacher_does_not_force_its_unused_camera_on_student(self):
        from isaaclab_suturebot.checkpoints import configure_camera

        cfg = self.config()
        configure_camera(cfg, {"mode": "teacher", "camera": {"width": 96, "height": 72}})
        self.assertEqual((cfg.image_width, cfg.image_height, cfg.camera_distance_scale), (192, 144, 0.65))

    def test_old_student_restores_wide_camera_and_recorded_history(self):
        from isaaclab_suturebot.checkpoints import configure_camera

        cfg = self.config()
        configure_camera(cfg, {"mode": "student", "camera": {"width": 96, "height": 72, "stereo_history": 2}})
        self.assertEqual(
            (cfg.image_width, cfg.image_height, cfg.stereo_history, cfg.camera_distance_scale), (96, 72, 2, 1.0)
        )

    def test_explicit_override_is_preserved_for_later_numerical_validation(self):
        from isaaclab_suturebot.checkpoints import configure_camera

        cfg = self.config()
        configure_camera(cfg, image_size=(256, 192), distance_scale=0.8)
        self.assertEqual((cfg.image_width, cfg.image_height, cfg.camera_distance_scale), (256, 192, 0.8))

    def test_invalid_image_geometry_is_rejected(self):
        from isaaclab_suturebot.checkpoints import configure_camera

        for size, scale in (((0, 72), 0.65), ((96, 7), 0.65), ((96, 72), float("nan")), ((96, 72), -1)):
            with self.subTest(size=size, scale=scale), self.assertRaises(ValueError):
                configure_camera(self.config(), image_size=size, distance_scale=scale)


if __name__ == "__main__":
    unittest.main()
