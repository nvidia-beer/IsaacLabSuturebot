"""Adversarial checks for contact-event success and student observation separation."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from isaaclab_suturebot.curriculum import EXTRACTION_DISCOUNT, PROPRIOCEPTION_DIM, STAGES, STATE_DIM, TaskProgress


def event(kind, time=1.0, error=0.0001):
    # The physical worker reports distance to both deforming material goals
    # for every accepted event, including puncture authorization.
    result = {
        "kind": kind,
        "time_s": time,
        "position_m": [0.0, 0.0, 0.0],
        "entry_error_m": 0.005,
        "exit_error_m": 0.005,
    }
    if kind in ("entry", "exit"):
        result[f"{kind}_error_m"] = error
    return result


def observation(env_id=0, events=()):
    return {
        "env_id": env_id,
        "needle_pose": np.array([0, 0, 0.001, 0, 0, 0, 1], dtype=float),
        "needle_velocity": np.zeros(6),
        "tip_position": np.array([0, 0, 0.001], dtype=float),
        "target_pose": np.array([0, 0, 0.001, 0, 0, 0, 1], dtype=float),
        "entry_position": np.zeros(3),
        "exit_position": np.array([0.005, 0, 0], dtype=float),
        "tissue_positions": np.zeros((4, 3)),
        "tissue_velocities": np.zeros((4, 3)),
        "diagnostics": {
            "interaction_events": list(events),
            "failure_reason": None,
            "task_status": "running",
            "status": "outside",
            "physical_time_s": 10.0,
            "engaged_track_length_m": 0.0,
        },
    }


def extraction_geometry():
    radius = 0.00945
    rest = 0.001 * np.array([[-1, -1, -2], [1, -1, -2], [-1, 1, -2], [-1, -1, 0]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    return {
        "tissue_rest_positions": rest,
        "reference_positions": rest.copy(),
        "reference_triangles": faces,
        "needle_centerline": np.array([[0, 0, 0], [-0.001, 0, 0]], dtype=float),
        "needle_radius": 0.00028,
        "needle_span": 2.375,
        "ready_pose": np.array([radius, 0, 0, 0, 0, 0, 1]),
        "insertion_plan": {
            "center": np.zeros(3),
            "radial": np.array([1, 0, 0]),
            "tangent": np.array([0, 1, 0]),
            "axis": np.array([0, 0, 1]),
            "local_basis": np.eye(3),
            "arc_center_local": np.array([-radius, 0, 0]),
            "radius": radius,
            "initial_angle": -0.2,
            "exit_angle": 0.882,
            "finish_angle": 1.05,
        },
    }


def extraction_observation(angle=0.882, length=0.006, env_id=0):
    obs = observation(env_id, [event("entry", 1), event("exit", 2)])
    radius = extraction_geometry()["insertion_plan"]["radius"]
    obs["needle_pose"] = np.array(
        [radius * np.cos(angle), radius * np.sin(angle), 0, 0, 0, np.sin(angle / 2), np.cos(angle / 2)]
    )
    obs["tip_position"] = obs["needle_pose"][:3].copy()
    obs["target_pose"] = obs["needle_pose"].copy()
    obs["exit_position"] = radius * np.array([np.cos(0.882), np.sin(0.882), 0])
    obs["diagnostics"]["engaged_track_length_m"] = length
    obs["tissue_positions"] = extraction_geometry()["tissue_rest_positions"].copy()
    return obs


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        self.actions = np.zeros((1, 6), dtype=np.float32)

    def assert_invalid_evidence_rejected(self, task, obs):
        try:
            _, done, metrics = task.update([obs], self.actions)
        except ValueError:
            return
        self.assertFalse(metrics["success"][0], "Invalid evidence must never establish task success")
        self.assertTrue(done[0] and metrics["failure"][0], "Invalid evidence must fail or be rejected explicitly")

    def test_constructor_rejects_undefined_stages_and_invalid_tolerances(self):
        with self.assertRaises(ValueError):
            TaskProgress(1, stage="knot_tie")
        for tolerance in (0, -0.001, np.nan, np.inf):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                TaskProgress(1, tolerance=tolerance)

    def test_nonfinite_and_wrong_shape_actions_are_rejected(self):
        task = TaskProgress(1)
        for actions in (np.full((1, 6), np.nan), np.full((1, 6), np.inf), np.zeros((2, 6)), np.zeros(6)):
            with self.subTest(shape=actions.shape), self.assertRaises(ValueError):
                task.update([observation()], actions)

    def test_tip_near_exit_without_events_never_completes_insertion(self):
        for stage in ("insert", "exit", "extract"):
            task = TaskProgress(1, stage)
            obs = observation()
            obs["tip_position"] = obs["exit_position"].copy()
            with self.subTest(stage=stage):
                _, done, metrics = task.update([obs], self.actions)
                self.assertFalse(done[0])
                self.assertFalse(metrics["success"][0])
                self.assertFalse(metrics["valid_entry"][0])

    def test_approach_success_does_not_claim_insertion_success(self):
        task = TaskProgress(1, "approach")
        _, done, metrics = task.update([observation()], self.actions)
        self.assertTrue(done[0] and metrics["success"][0])
        self.assertFalse(metrics["valid_entry"][0])
        self.assertFalse(metrics["valid_exit"][0])

    def test_contact_prevents_approach_success(self):
        task = TaskProgress(1, "approach")
        reward, done, metrics = task.update([observation(events=[event("entry")])], self.actions)
        self.assertFalse(metrics["success"][0])
        self.assertTrue(done[0] and metrics["failure"][0])
        self.assertLess(reward[0], 0)

    def test_exit_before_entry_does_not_succeed(self):
        task = TaskProgress(1, "exit")
        _, done, metrics = task.update([observation(events=[event("exit", 0.5), event("entry", 1)])], self.actions)
        self.assertFalse(done[0])
        self.assertTrue(metrics["valid_entry"][0])
        self.assertFalse(metrics["valid_exit"][0])

    def test_puncture_authorization_is_not_material_entry(self):
        task = TaskProgress(1, "insert")
        _, done, metrics = task.update([observation(events=[event("puncture")])], self.actions)
        self.assertFalse(done[0])
        self.assertFalse(metrics["valid_entry"][0])

    def test_first_inaccurate_entry_cannot_be_overwritten_by_retry(self):
        task = TaskProgress(1, "exit")
        events = [event("entry", 1, 0.004), event("entry", 2), event("exit", 3)]
        _, done, metrics = task.update([observation(events=events)], self.actions)
        self.assertTrue(done[0] and metrics["failure"][0])
        self.assertFalse(metrics["success"][0])
        self.assertAlmostEqual(metrics["first_entry_error_m"][0], 0.004)

    def test_intermediate_wound_gap_crossings_are_not_a_second_target_pair(self):
        task = TaskProgress(1, "exit")
        events = [event("entry", 1), event("exit", 2, 0.004), event("entry", 3, 0.003)]
        _, done, metrics = task.update([observation(events=events)], self.actions)
        self.assertFalse(done[0])
        self.assertTrue(metrics["valid_entry"][0])
        self.assertFalse(metrics["valid_exit"][0])
        events.append(event("exit", 4))
        _, done, metrics = task.update([observation(events=events)], self.actions)
        self.assertTrue(done[0] and metrics["success"][0])
        self.assertAlmostEqual(metrics["first_entry_error_m"][0], 0.0001)

    def test_missing_event_precision_cannot_establish_success(self):
        for missing in ("entry_error_m", "exit_error_m"):
            task = TaskProgress(1, "exit")
            events = [event("entry", 1), event("exit", 2)]
            events[0 if missing.startswith("entry") else 1].pop(missing)
            with self.subTest(missing=missing):
                _, _, metrics = task.update([observation(events=events)], self.actions)
                self.assertFalse(metrics["success"][0])

    def test_nonfinite_or_negative_event_errors_cannot_succeed(self):
        for kind in ("entry", "exit"):
            for error in (np.nan, np.inf, -np.inf, -0.0001):
                events = [event("entry", 1), event("exit", 2)]
                events[0 if kind == "entry" else 1][f"{kind}_error_m"] = error
                with self.subTest(kind=kind, error=error):
                    task = TaskProgress(1, "exit")
                    try:
                        _, _, metrics = task.update([observation(events=events)], self.actions)
                    except ValueError:
                        continue
                    self.assertFalse(metrics["success"][0])

    def test_nonfinite_or_negative_event_timestamps_are_rejected(self):
        for kind in ("entry", "exit"):
            for time in (-1.0, np.nan, np.inf, -np.inf):
                events = [event("entry", 1), event("exit", 2)]
                events[0 if kind == "entry" else 1]["time_s"] = time
                with self.subTest(kind=kind, time=time):
                    self.assert_invalid_evidence_rejected(TaskProgress(1, "exit"), observation(events=events))

    def test_old_events_use_event_time_error_not_later_deformed_goals(self):
        task = TaskProgress(1, "exit")
        obs = observation(events=[event("entry", 1), event("exit", 2)])
        obs["entry_position"] += 0.03
        obs["exit_position"] += 0.04
        _, done, metrics = task.update([obs], self.actions)
        self.assertTrue(done[0] and metrics["success"][0])
        self.assertAlmostEqual(metrics["first_entry_error_m"][0], 0.0001)
        self.assertAlmostEqual(metrics["final_exit_error_m"][0], 0.0001)

    def test_failed_solver_state_dominates_valid_events_and_never_latches_success(self):
        task = TaskProgress(1, "exit")
        obs = observation(events=[event("entry", 1), event("exit", 2)])
        obs["diagnostics"]["failure_reason"] = "coupling did not converge"
        reward, done, metrics = task.update([obs], self.actions)
        self.assertTrue(done[0] and metrics["failure"][0])
        self.assertFalse(metrics["success"][0])
        self.assertLess(reward[0], 0)
        obs["diagnostics"]["failure_reason"] = None
        _, done, metrics = task.update([obs], self.actions)
        self.assertFalse(metrics["success"][0], "A terminal failed trial must stay failed until reset")
        self.assertTrue(done[0] and metrics["failure"][0])

    def test_failed_status_is_sufficient_without_a_failure_reason(self):
        for field in ("status", "task_status"):
            obs = observation(events=[event("entry", 1), event("exit", 2)])
            obs["diagnostics"][field] = "failed"
            with self.subTest(field=field):
                self.assert_invalid_evidence_rejected(TaskProgress(1, "exit"), obs)

    def test_nonfinite_physical_state_and_goals_never_succeed(self):
        for key in (
            "needle_pose",
            "needle_velocity",
            "tip_position",
            "entry_position",
            "exit_position",
            "tissue_positions",
            "tissue_velocities",
        ):
            obs = observation(events=[event("entry", 1), event("exit", 2)])
            obs[key].flat[0] = np.nan
            with self.subTest(key=key):
                self.assert_invalid_evidence_rejected(TaskProgress(1, "exit"), obs)

    def test_duplicate_history_does_not_repeat_event_or_completion_bonus(self):
        task = TaskProgress(1, "exit")
        obs = observation(events=[event("entry", 1), event("exit", 2)])
        first, _, _ = task.update([obs], self.actions)
        repeated, _, _ = task.update([obs], self.actions)
        self.assertAlmostEqual(float(first[0] - repeated[0]), 25.0, places=5)
        self.assertLess(repeated[0], 1.0)

    def test_history_cannot_shrink_without_reset(self):
        task = TaskProgress(1, "exit")
        task.update([observation(events=[event("entry")])], self.actions)
        with self.assertRaisesRegex(ValueError, "history shrank"):
            task.update([observation()], self.actions)

    def test_selective_reset_clears_only_selected_scene(self):
        task = TaskProgress(2, "exit")
        actions = np.zeros((2, 6))
        finished = [observation(i, [event("entry", 1), event("exit", 2)]) for i in range(2)]
        task.update(finished, actions)
        task.reset([0])
        self.assertEqual(task.seen.tolist(), [0, 2])
        self.assertEqual(task.entry_valid.tolist(), [False, True])
        self.assertEqual(task.exit_valid.tolist(), [False, True])
        self.assertEqual(task.completed.tolist(), [False, True])
        self.assertTrue(np.isnan(task.first_entry_error[0]))
        _, done, metrics = task.update([observation(0), finished[1]], actions)
        self.assertFalse(done[0])
        self.assertTrue(metrics["success"][1])

    def test_extract_requires_target_exit_and_empty_material_track(self):
        for stage in ("exit", "extract"):
            task = TaskProgress(1, stage)
            obs = observation(events=[event("entry", 1), event("exit", 2)])
            obs["diagnostics"]["engaged_track_length_m"] = 0.002
            _, _, metrics = task.update([obs], self.actions)
            with self.subTest(stage=stage):
                self.assertEqual(bool(metrics["success"][0]), stage == "exit")
        task = TaskProgress(1, "extract")
        obs["diagnostics"]["engaged_track_length_m"] = 0
        _, _, metrics = task.update([obs], self.actions)
        self.assertFalse(metrics["success"][0], "Without full-pad geometry, extraction clearance is uncertified")
        self.assertTrue(np.isnan(metrics["extraction_clearance_lower_bound_m"][0]))

    def test_extract_clear_planned_endpoint_requires_physical_events_and_empty_track(self):
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        obs = extraction_observation(angle=3.425, length=0)
        _, done, metrics = task.update([obs], self.actions)
        self.assertTrue(done[0] and metrics["success"][0])
        self.assertGreater(metrics["extraction_clearance_lower_bound_m"][0], 0)
        for issue in ("events", "status", "engagement", "speed"):
            incomplete = copy.deepcopy(obs)
            if issue == "events":
                incomplete["diagnostics"]["interaction_events"] = []
            elif issue == "status":
                incomplete["diagnostics"]["status"] = "inside"
            elif issue == "engagement":
                incomplete["diagnostics"]["engaged_track_length_m"] = 0.001
            else:
                incomplete["needle_velocity"][0] = 0.1
            task.reset([0])
            with self.subTest(issue=issue):
                _, _, metrics = task.update([incomplete], self.actions)
                self.assertFalse(metrics["success"][0])

    def test_reported_extraction_limits_match_strict_task_boundaries_without_angular_or_dwell_limit(self):
        from isaaclab_suturebot.terminal_evidence import extraction_success_requirements, terminal_evidence

        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        requirements = extraction_success_requirements(task.tolerance)
        for key in ("linear_speed_m_s", "engaged_track_length_m"):
            limit = requirements[key]["limit"]
            self.assertEqual(requirements[key]["operator"], "<")
            for value, expected in ((np.nextafter(limit, 0), True), (limit, False)):
                task.reset([0])
                obs = extraction_observation(angle=3.425, length=0)
                # A first update with rapid angular motion can still succeed:
                # the current rule has neither an angular threshold nor dwell.
                obs["needle_velocity"][5] = 100
                if key == "linear_speed_m_s":
                    obs["needle_velocity"][0] = value
                else:
                    obs["diagnostics"][key] = value
                _, _, metrics = task.update([obs], self.actions)
                evidence = terminal_evidence(obs, metrics, 0)
                with self.subTest(key=key, value=value):
                    self.assertEqual(bool(metrics["success"][0]), expected)
                    self.assertEqual(evidence[key], value)
                    self.assertEqual(evidence["angular_speed_rad_s"], 100)
        self.assertIsNone(requirements["angular_speed_rad_s"])
        self.assertIsNone(requirements["dwell_time_s"])

    def test_extract_progress_rewards_real_withdrawal_away_from_tip_exit(self):
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        start = extraction_observation()
        task.update([start], self.actions)
        advancing = extraction_observation(angle=2.0, length=0.003)
        self.assertGreater(
            np.linalg.norm(advancing["tip_position"] - advancing["exit_position"]),
            np.linalg.norm(start["tip_position"] - start["exit_position"]),
        )
        reward, done, metrics = task.update([advancing], self.actions)
        self.assertGreater(reward[0], 0.5)
        self.assertFalse(done[0] or metrics["success"][0])
        self.assertTrue(metrics["valid_exit"][0])

    def test_extract_phase_starts_without_potential_jump_and_parking_has_no_bonus(self):
        obs = extraction_observation()
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        old_target_task = TaskProgress(1, "exit", geometry=extraction_geometry())
        task.update([obs], self.actions)
        old_target_task.update([obs], self.actions)
        self.assertAlmostEqual(task.previous_potential[0], old_target_task.previous_potential[0])
        for _ in range(5):
            reward, done, _ = task.update([obs], self.actions)
            self.assertAlmostEqual(float(reward[0]), -0.001, places=6)
            self.assertFalse(done[0])

    def test_extract_command_without_actual_motion_cannot_earn_pose_progress(self):
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        obs = extraction_observation()
        task.update([obs], self.actions)
        obs["target_pose"] = task.extraction_goal.copy()
        reward, _, _ = task.update([obs], self.actions)
        self.assertLess(reward[0], 0)
        moving = extraction_observation(angle=2.0)
        reward, done, _ = task.update([moving], self.actions)
        self.assertGreater(reward[0], 0)
        self.assertFalse(done[0], "Pose progress alone cannot certify physical release")

    def test_extract_replayed_exit_and_later_track_growth_do_not_rebase_progress(self):
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        obs = extraction_observation()
        task.update([obs], self.actions)
        frozen = (task.extraction_length.copy(), task.extraction_pose_error.copy(), task.extraction_potential.copy())
        obs["diagnostics"]["engaged_track_length_m"] = 0.008
        obs["diagnostics"]["interaction_events"].append(event("exit", 3))
        reward, _, _ = task.update([obs], self.actions)
        self.assertLess(reward[0], 0)
        for before, after in zip(
            frozen, (task.extraction_length, task.extraction_pose_error, task.extraction_potential), strict=True
        ):
            np.testing.assert_array_equal(before, after)
        reward, _, _ = task.update([obs], self.actions)
        self.assertLess(reward[0], 0)

    def test_extract_progress_cycle_cannot_farm_discounted_reward(self):
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        start = extraction_observation()
        task.update([start], self.actions)
        forward, _, _ = task.update([extraction_observation(angle=2.0, length=0.003)], self.actions)
        backward, _, _ = task.update([start], self.actions)
        self.assertGreater(forward[0], 0)
        self.assertLess(backward[0], 0)
        self.assertLess(float(forward[0] + EXTRACTION_DISCOUNT * backward[0]), 0)

    def test_extract_failure_freezes_phase_and_cannot_later_recover_without_reset(self):
        task = TaskProgress(1, "extract", geometry=extraction_geometry())
        task.update([extraction_observation()], self.actions)
        potential = task.previous_potential.copy()
        bad = extraction_observation(angle=3.425, length=0)
        bad["diagnostics"]["failure_reason"] = "coupling failed"
        reward, done, metrics = task.update([bad], self.actions)
        self.assertTrue(done[0] and metrics["failure"][0])
        self.assertFalse(metrics["success"][0])
        self.assertLess(reward[0], -4)
        np.testing.assert_array_equal(task.previous_potential, potential)
        bad["diagnostics"]["failure_reason"] = None
        _, _, metrics = task.update([bad], self.actions)
        self.assertTrue(metrics["failure"][0])
        self.assertFalse(metrics["success"][0])

    def test_extract_rejects_nonphysical_engagement_lengths(self):
        for length in (np.nan, np.inf, -0.001):
            task = TaskProgress(1, "extract", geometry=extraction_geometry())
            obs = extraction_observation(length=length)
            with self.subTest(length=length):
                reward, done, metrics = task.update([obs], self.actions)
                self.assertTrue(done[0] and metrics["failure"][0])
                self.assertFalse(metrics["success"][0])
                self.assertTrue(np.isfinite(reward).all())
                self.assertTrue(np.isnan(task.extraction_potential[0]))

    def test_extract_selective_reset_clears_phase_and_keeps_other_scene_baselines(self):
        task = TaskProgress(2, "extract", geometry=extraction_geometry())
        actions = np.zeros((2, 6))
        observations = [extraction_observation(env_id=i) for i in range(2)]
        task.update(observations, actions)
        retained = [
            value[1] for value in (task.extraction_length, task.extraction_pose_error, task.extraction_potential)
        ]
        task.reset([0])
        for value, expected in zip(
            (task.extraction_length, task.extraction_pose_error, task.extraction_potential), retained, strict=True
        ):
            self.assertTrue(np.isnan(value[0]))
            self.assertEqual(value[1], expected)
        fresh = extraction_observation(length=0.004, env_id=0)
        task.update([fresh, observations[1]], actions)
        self.assertEqual(task.extraction_length.tolist(), [0.004, 0.006])

    def test_valid_teacher_and_student_features_have_declared_finite_dimensions(self):
        task = TaskProgress(1)
        teacher = task.features([observation()], self.actions)
        student = task.proprioception([observation()], self.actions)
        self.assertEqual(teacher.shape, (1, STATE_DIM))
        self.assertEqual(student.shape, (1, PROPRIOCEPTION_DIM))
        self.assertTrue(np.isfinite(teacher).all() and np.isfinite(student).all())

    def test_student_proprioception_does_not_leak_simulated_state(self):
        task = TaskProgress(1)
        original = observation()
        altered = copy.deepcopy(original)
        for key in (
            "needle_pose",
            "needle_velocity",
            "tip_position",
            "entry_position",
            "exit_position",
            "tissue_positions",
            "tissue_velocities",
        ):
            altered[key] += 10
        altered["diagnostics"]["maximum_interface_force_N"] = 1e6
        altered["diagnostics"]["current_deformation_m"] = 0.1
        altered["diagnostics"]["engaged_track_length_m"] = 100
        before = task.proprioception([original], self.actions)
        task.entry_valid[:] = task.exit_valid[:] = task.first_entry[:] = True
        after = task.proprioception([altered], self.actions)
        np.testing.assert_array_equal(before, after)

    def test_student_receives_command_action_and_stage(self):
        for index, stage in enumerate(STAGES):
            task = TaskProgress(1, stage)
            obs = observation()
            actions = np.full((1, 6), 0.25)
            student = task.proprioception([obs], actions)[0]
            np.testing.assert_allclose(student[:3], obs["target_pose"][:3] / 0.1)
            np.testing.assert_array_equal(student[3:7], obs["target_pose"][3:])
            np.testing.assert_array_equal(student[7:13], actions[0])
            np.testing.assert_array_equal(student[13:], np.eye(len(STAGES))[index])


if __name__ == "__main__":
    unittest.main()
