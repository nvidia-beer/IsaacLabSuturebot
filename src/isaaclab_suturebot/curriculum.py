"""Single-pair needle-throw stages and accepted-event task accounting.

These stages cover the held-needle part of SutureBot's needle throw. Pickup,
bimanual handoff, thread pull-through, and knot tying require additional
mechanisms and are deliberately not registered as completed tasks here.
"""

from __future__ import annotations

import numpy as np

from isaaclab_suturebot.control import (
    GRASP_OBSERVATION_FIELDS,
    action_dimension,
    proprioception_dimension,
    teacher_dimension,
    validate_control_mode,
)

STAGES = ("approach", "insert", "exit", "extract")
STATE_DIM = 43
PROPRIOCEPTION_DIM = 17
# Matches StatePPORunnerCfg.algorithm.gamma. Only post-exit extraction shaping
# uses this discount; the other curricula retain their existing rewards.
EXTRACTION_DISCOUNT = 0.995


class TaskProgress:
    """Latch task milestones once, using material-goal errors at event time.

    Every stage starts with a physically held needle outside tissue. Later
    stages retain earlier requirements. Crossing the wound gap may produce
    intermediate exits and re-entries; a single pair is not a single event.
    """

    def __init__(
        self,
        num_envs,
        stage="approach",
        geometry=None,
        tolerance=0.001,
        *,
        control_mode="free_needle",
        grasp_contact_force_threshold_n=1e-5,
    ):
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        if num_envs < 1 or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Positive scene count and finite positive tolerance required")
        if not np.isfinite(grasp_contact_force_threshold_n) or grasp_contact_force_threshold_n <= 0:
            raise ValueError("Grasp contact force threshold must be finite and positive")
        self.grasp_contact_force_threshold_n = float(grasp_contact_force_threshold_n)
        self.control_mode = validate_control_mode(control_mode)
        self.action_dim = action_dimension(control_mode)
        self.num_envs, self.stage, self.geometry, self.tolerance = num_envs, stage, geometry, tolerance
        self.stage_index = STAGES.index(stage)
        self.seen = np.zeros(num_envs, dtype=np.int64)
        self.first_entry = np.zeros(num_envs, dtype=bool)
        self.entry_valid = np.zeros(num_envs, dtype=bool)
        self.exit_valid = np.zeros(num_envs, dtype=bool)
        self.wrong_entry = np.zeros(num_envs, dtype=bool)
        self.entry_time = np.full(num_envs, np.inf)
        self.first_entry_error = np.full(num_envs, np.nan)
        self.final_exit_error = np.full(num_envs, np.nan)
        self.previous_potential = np.full(num_envs, np.nan)
        self.previous_action = np.zeros((num_envs, self.action_dim), dtype=np.float32)
        self.completed = np.zeros(num_envs, dtype=bool)
        self.failed = np.zeros(num_envs, dtype=bool)
        self.event_time = np.full(num_envs, -np.inf)
        self.extraction_length = np.full(num_envs, np.nan)
        self.extraction_pose_error = np.full(num_envs, np.nan)
        self.extraction_potential = np.full(num_envs, np.nan)
        self.extraction_goal = None
        self.extraction_clearance = None
        if stage == "extract" and geometry is not None:
            from isaaclab_suturebot.clearance import ExtractionClearance
            from isaaclab_suturebot.reference import pose_at

            try:
                plan = geometry["insertion_plan"]
                self.extraction_goal = pose_at(plan, plan["finish_angle"] + geometry["needle_span"])
            except KeyError as error:
                raise ValueError(f"Missing extraction plan geometry: {error.args[0]}") from error
            self.extraction_clearance = ExtractionClearance(geometry, self.extraction_goal)

    def reset(self, env_ids):
        indices = np.asarray(env_ids, dtype=int)
        for value in (
            self.seen,
            self.first_entry,
            self.entry_valid,
            self.exit_valid,
            self.wrong_entry,
            self.completed,
            self.failed,
        ):
            value[indices] = 0
        self.entry_time[indices] = np.inf
        self.event_time[indices] = -np.inf
        for value in (
            self.first_entry_error,
            self.final_exit_error,
            self.previous_potential,
            self.extraction_length,
            self.extraction_pose_error,
            self.extraction_potential,
        ):
            value[indices] = np.nan
        self.previous_action[indices] = 0

    def _ready_distance(self, item):
        if self.geometry is None:
            goal = np.asarray(item["entry_position"]) + np.array([0.0, 0.0, 0.001])
            return float(np.linalg.norm(item["tip_position"] - goal)), 0.0
        ready = np.asarray(self.geometry["ready_pose"])
        current = np.asarray(item["needle_pose"])
        distance = float(np.linalg.norm(ready[:3] - current[:3]))
        cosine = abs(float(np.dot(ready[3:], current[3:])))
        angle = 2 * np.arccos(np.clip(cosine, 0, 1))
        return distance, float(angle)

    def _extraction_distance(self, item):
        if self.extraction_goal is None:
            return 0.0
        current = np.asarray(item["needle_pose"])
        distance = float(np.linalg.norm(current[:3] - self.extraction_goal[:3]))
        cosine = abs(float(np.dot(current[3:], self.extraction_goal[3:])))
        angle = 2 * np.arccos(np.clip(cosine, 0, 1))
        return distance + self.geometry["insertion_plan"]["radius"] * float(angle)

    def _extraction_progress_potential(self, index, item, potential):
        """Anchor the phase once so exit itself cannot invent shaping progress."""
        length = float(item["diagnostics"]["engaged_track_length_m"])
        error = self._extraction_distance(item)
        if np.isnan(self.extraction_potential[index]):
            self.extraction_length[index] = length
            self.extraction_pose_error[index] = error
            self.extraction_potential[index] = potential
        initial_length, initial_error = self.extraction_length[index], self.extraction_pose_error[index]
        unloading = float(np.clip(1 - length / initial_length, 0, 1)) if initial_length > 0 else 0.0
        progress = unloading
        if self.extraction_goal is not None:
            pose_progress = float(np.clip(1 - error / initial_error, 0, 1)) if initial_error > 1e-9 else 0.0
            progress = 0.5 * (unloading + pose_progress)
        return self.extraction_potential[index] + progress

    def update(self, observations, actions):
        if len(observations) != self.num_envs:
            raise ValueError("Expected one observation per scene")
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite [num_envs, {self.action_dim}] actions")
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        successes = np.zeros(self.num_envs, dtype=bool)
        failures = np.zeros(self.num_envs, dtype=bool)
        grasp_contact = np.zeros(self.num_envs, dtype=bool)
        clearances = np.full(self.num_envs, np.nan)
        for index, item in enumerate(observations):
            diagnostics = item["diagnostics"]
            finite = all(
                np.isfinite(item[key]).all()
                for key in (
                    "needle_pose",
                    "needle_velocity",
                    "tip_position",
                    "entry_position",
                    "exit_position",
                    "target_pose",
                    "tissue_positions",
                    "tissue_velocities",
                )
                if key in item
            )
            if self.control_mode == "physical_grasp":
                finite &= all(
                    key in item and np.asarray(item[key]).shape == shape and np.isfinite(item[key]).all()
                    for key, shape in GRASP_OBSERVATION_FIELDS.items()
                )
                thread = np.asarray(item.get("thread_positions", []))
                bodies = np.asarray(item.get("rigid_body_poses", []))
                twists = np.asarray(item.get("rigid_body_velocities", []))
                finite &= bool(
                    thread.ndim == 2
                    and thread.shape[-1:] == (3,)
                    and len(thread) >= 2
                    and np.isfinite(thread).all()
                    and bodies.ndim == 2
                    and bodies.shape[-1:] == (7,)
                    and len(bodies) >= 4
                    and twists.shape == (len(bodies), 6)
                    and np.isfinite(bodies).all()
                    and np.isfinite(twists).all()
                )
                if finite:
                    counts = np.asarray(item["jaw_contact_count"])
                    finite &= bool(
                        np.all(np.asarray(item["jaw_contact_normal_force_n"]) >= 0)
                        and np.all(counts >= 0)
                        and np.all(counts == np.floor(counts))
                    )
                    grasp_contact[index] = bool(
                        finite
                        and np.all(counts > 0)
                        and np.all(
                            np.asarray(item["jaw_contact_normal_force_n"]) >= self.grasp_contact_force_threshold_n
                        )
                    )
            failures[index] = (
                self.failed[index]
                or bool(diagnostics.get("failure_reason"))
                or diagnostics.get("status") == "failed"
                or diagnostics.get("task_status") == "failed"
                or not finite
            )
            if self.stage == "extract":
                length = float(diagnostics.get("engaged_track_length_m", np.nan))
                failures[index] |= not np.isfinite(length) or length < 0
                if self.extraction_clearance is not None and not failures[index]:
                    try:
                        clearances[index] = self.extraction_clearance.lower_bound(
                            item["needle_pose"], item["tissue_positions"]
                        )
                    except (ValueError, KeyError):
                        failures[index] = True
            events = diagnostics.get("interaction_events", [])
            if len(events) < self.seen[index]:
                raise ValueError("Physical event history shrank without a task reset")
            milestone = 0.0
            for event in events[self.seen[index] :]:
                if failures[index]:
                    break
                event_time = float(event.get("time_s", np.nan))
                errors = [float(event.get(key, np.nan)) for key in ("entry_error_m", "exit_error_m")]
                if (
                    not np.isfinite([event_time, *errors]).all()
                    or event_time < 0
                    or event_time < self.event_time[index]
                    or min(errors) < 0
                ):
                    failures[index] = True
                    break
                self.event_time[index] = event_time
                if event["kind"] == "entry" and not self.first_entry[index]:
                    self.first_entry[index] = True
                    self.entry_time[index] = float(event["time_s"])
                    # Missing event-time metrics cannot establish precision.
                    error = float(event.get("entry_error_m", np.inf))
                    self.first_entry_error[index] = error
                    self.entry_valid[index] = error <= self.tolerance
                    self.wrong_entry[index] = not self.entry_valid[index]
                    if self.entry_valid[index]:
                        milestone += 5.0
                if (
                    event["kind"] == "exit"
                    and self.entry_valid[index]
                    and not self.exit_valid[index]
                    and float(event["time_s"]) >= self.entry_time[index]
                    and float(event.get("exit_error_m", np.inf)) <= self.tolerance
                ):
                    self.exit_valid[index] = True
                    self.final_exit_error[index] = float(event["exit_error_m"])
                    milestone += 10.0
            self.seen[index] = len(events)
            failures[index] |= self.wrong_entry[index]
            # An approach trial ends before puncture. Even an accurately placed
            # entry invalidates that stage and otherwise leaves an impossible
            # episode running with contact states outside its teacher's task.
            if self.stage == "approach":
                failures[index] |= self.first_entry[index]
            self.failed[index] |= failures[index]

            ready_distance, ready_angle = self._ready_distance(item)
            approach = ready_distance <= 0.0002 and ready_angle <= 0.15
            approach &= np.linalg.norm(item["needle_velocity"][:3]) < 0.01
            if self.stage == "approach":
                successes[index] = approach and not self.first_entry[index]
                distance = ready_distance + 0.002 * ready_angle
            else:
                target = item["exit_position"] if self.entry_valid[index] else item["entry_position"]
                distance = float(np.linalg.norm(item["tip_position"] - target))
                if self.stage == "insert":
                    successes[index] = self.entry_valid[index]
                elif self.stage == "exit":
                    successes[index] = self.exit_valid[index]
                else:
                    # Needle extraction only; no claim that a thread was pulled.
                    successes[index] = (
                        self.exit_valid[index]
                        and diagnostics.get("status") == "outside"
                        and diagnostics.get("engaged_track_length_m", np.inf) < 1e-5
                        and np.linalg.norm(item["needle_velocity"][:3]) < 0.01
                        # Status/track bookkeeping concerns tip interactions;
                        # the trailing shaft may still intersect inactive pad.
                        and clearances[index] > 0
                    )
            successes[index] &= not failures[index]
            potential = float(np.exp(-distance / 0.003)) if np.isfinite(distance) else 0.0
            extracting = self.stage == "extract" and self.exit_valid[index]
            if extracting and not failures[index]:
                potential = self._extraction_progress_potential(index, item, potential)
            elif self.stage == "extract" and failures[index]:
                # Rejected state must not change the extraction phase or earn
                # progress; failure remains terminal until an explicit reset.
                potential = self.previous_potential[index]
                if np.isnan(potential):
                    potential = 0.0
            change = 0 if np.isnan(self.previous_potential[index]) else potential - self.previous_potential[index]
            if extracting and not failures[index]:
                progress = potential - self.extraction_potential[index]
                change -= (1 - EXTRACTION_DISCOUNT) * progress
            self.previous_potential[index] = potential
            if self.control_mode == "physical_grasp":
                successes[index] &= grasp_contact[index]
            standing_reward = 0.0 if extracting else 0.02 * potential
            rewards[index] = standing_reward + 2 * change - 0.001
            rewards[index] -= 0.001 * float(np.dot(actions[index], actions[index]))
            delta = actions[index] - self.previous_action[index]
            rewards[index] -= 0.0005 * float(np.dot(delta, delta))
            if failures[index]:
                rewards[index] -= 5.0
            else:
                rewards[index] += milestone
                if successes[index] and not self.completed[index]:
                    rewards[index] += 10.0
            self.completed[index] |= successes[index]
        self.previous_action[:] = actions
        metrics = {
            "success": successes,
            "failure": failures,
            "valid_entry": self.entry_valid.copy(),
            "valid_exit": self.exit_valid.copy(),
            "first_entry_error_m": self.first_entry_error.copy(),
            "final_exit_error_m": self.final_exit_error.copy(),
        }
        if self.control_mode == "physical_grasp":
            metrics["bilateral_grasp_contact"] = grasp_contact
        if self.stage == "extract":
            metrics["extraction_clearance_lower_bound_m"] = clearances
        return rewards, successes | failures, metrics

    def features(self, observations, actions):
        """Privileged state for the PPO teacher and critic, never the student."""
        result = np.zeros((self.num_envs, teacher_dimension(self.control_mode)), dtype=np.float32)
        stage = np.eye(len(STAGES))[self.stage_index]
        for index, item in enumerate(observations):
            entry = np.asarray(item["entry_position"])
            pose = np.asarray(item["needle_pose"])
            target = np.asarray(
                item["gripper_target_pose"] if self.control_mode == "physical_grasp" else item["target_pose"]
            )
            velocity = np.asarray(item["needle_velocity"]) / np.array([0.01, 0.01, 0.01, 1, 1, 1])
            diag = item["diagnostics"]
            values = np.concatenate(
                (
                    (pose[:3] - entry) / 0.01,
                    pose[3:],
                    velocity,
                    (np.asarray(item["tip_position"]) - entry) / 0.01,
                    (np.asarray(item["exit_position"]) - entry) / 0.01,
                    (target[:3] - entry) / 0.01,
                    target[3:],
                    [self.entry_valid[index], self.exit_valid[index], self.first_entry[index], self.wrong_entry[index]],
                    actions[index],
                    stage,
                    [
                        diag.get("current_deformation_m", 0) / 0.01,
                        diag.get("maximum_interface_force_N", 0) / 0.1,
                        diag.get("engaged_track_length_m", 0) / 0.01,
                    ],
                )
            )
            if self.control_mode == "physical_grasp":
                gripper = np.asarray(item["gripper_pose"])
                relative = np.asarray(item["needle_relative_pose"])
                values = np.r_[
                    values,
                    (gripper[:3] - entry) / 0.01,
                    gripper[3:],
                    np.asarray(item["gripper_velocity"]) / [0.01, 0.01, 0.01, 1, 1, 1],
                    item["jaw_position_rad"],
                    item["jaw_velocity_rad_s"],
                    item["jaw_target_rad"],
                    np.asarray(item["jaw_contact_normal_force_n"]) / 0.1,
                    relative[:3] / 0.01,
                    relative[3:],
                ]
            result[index] = values
        return result

    def proprioception(self, observations, actions):
        """Commanded tool pose, last action, stage; excludes simulated state."""
        result = np.zeros((self.num_envs, proprioception_dimension(self.control_mode)), dtype=np.float32)
        stage = np.eye(len(STAGES))[self.stage_index]
        for index, item in enumerate(observations):
            target = np.asarray(
                item["gripper_target_pose"] if self.control_mode == "physical_grasp" else item["target_pose"]
            )
            values = np.r_[target[:3] / 0.1, target[3:], actions[index], stage]
            if self.control_mode == "physical_grasp":
                values = np.r_[values, item["jaw_target_rad"]]
            result[index] = values
        return result
