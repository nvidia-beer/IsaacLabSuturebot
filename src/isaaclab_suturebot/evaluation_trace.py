"""Optional numerical evaluation traces, with no image storage or policy inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from isaaclab_suturebot.control import (
    GRASP_OBSERVATION_FIELDS,
    action_dimension,
    control_contract,
    teacher_dimension,
    validate_control_mode,
)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


class EvaluationTrace:
    """Copy pre-action state and post-step outcomes before reset aliases change.

    The native environment may automatically reset a completed world while its
    neighbours finish. All rows retain their actual values; first_episode_mask
    marks only transitions through that world's first terminal step, inclusive.
    """

    def __init__(self, num_envs, *, control_mode="free_needle"):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("Trace requires a positive number of worlds")
        self.control_mode = validate_control_mode(control_mode)
        self.num_envs = num_envs
        self.completed = np.zeros(num_envs, dtype=bool)
        self.rows = []
        self.pending = None

    def before_step(self, snapshots, teacher_state, actions):
        if self.pending is not None:
            raise ValueError("A trace step is already awaiting its outcome")
        if len(snapshots) != self.num_envs:
            raise ValueError("Trace snapshots must match the number of worlds")
        row = {}
        for name, size in (("needle_pose", 7), ("target_pose", 7), ("needle_velocity", 6), ("tip_position", 3)):
            row[name] = np.stack([_array(item[name]) for item in snapshots])
            if row[name].shape != (self.num_envs, size) or not np.isfinite(row[name]).all():
                raise ValueError(f"Trace {name} must be finite [world,{size}]")
        if self.control_mode == "physical_grasp":
            for name, shape in GRASP_OBSERVATION_FIELDS.items():
                row[name] = np.stack([_array(item[name]) for item in snapshots])
                if row[name].shape != (self.num_envs, *shape) or not np.isfinite(row[name]).all():
                    raise ValueError(f"Trace {name} must be finite and match the physical grasp contract")
            for name, width in (("rigid_body_poses", 7), ("rigid_body_velocities", 6), ("thread_positions", 3)):
                row[name] = np.stack([_array(item[name]) for item in snapshots])
                if (
                    row[name].ndim != 3
                    or row[name].shape[0] != self.num_envs
                    or row[name].shape[-1] != width
                    or not np.isfinite(row[name]).all()
                ):
                    raise ValueError(f"Trace {name} must be finite [world,item,{width}]")
        row["teacher_state"] = _array(teacher_state)
        row["executed_actions"] = _array(actions)
        if (
            row["teacher_state"].shape != (self.num_envs, teacher_dimension(self.control_mode))
            or not np.isfinite(row["teacher_state"]).all()
        ):
            raise ValueError(f"Trace teacher_state must be finite [world,{teacher_dimension(self.control_mode)}]")
        if (
            row["executed_actions"].shape != (self.num_envs, action_dimension(self.control_mode))
            or not np.isfinite(row["executed_actions"]).all()
            or np.any(np.abs(row["executed_actions"]) > 1)
        ):
            raise ValueError(
                f"Trace executed_actions must contain bounded finite [world,{action_dimension(self.control_mode)}] solver commands"
            )
        row["env_ids"] = np.asarray([item["env_id"] for item in snapshots], dtype=np.int64)
        row["reset_count"] = np.asarray([item["reset_count"] for item in snapshots], dtype=np.int64)
        row["physical_time_s"] = np.asarray([item["diagnostics"]["physical_time_s"] for item in snapshots])
        if (
            not np.array_equal(row["env_ids"], np.arange(self.num_envs))
            or not np.isfinite(row["physical_time_s"]).all()
        ):
            raise ValueError("Trace world order and physical times must match actual finite snapshots")
        row["first_episode_mask"] = ~self.completed.copy()
        self.pending = row

    def after_step(self, rewards, dones, timeouts, metrics):
        if self.pending is None:
            raise ValueError("Trace outcome has no matching pre-action state")
        row = self.pending
        row["rewards"] = _array(rewards)
        row["dones"], row["timeouts"] = _array(dones).astype(bool), _array(timeouts).astype(bool)
        if any(row[key].shape != (self.num_envs,) for key in ("rewards", "dones", "timeouts")):
            raise ValueError("Trace rewards/dones/timeouts must have one value per world")
        if not np.isfinite(row["rewards"]).all() or np.any(row["timeouts"] & ~row["dones"]):
            raise ValueError("Trace rewards must be finite and timeouts must terminate their episode")
        for key, values in metrics.items():
            values = _array(values)
            if values.shape != (self.num_envs,) or values.dtype.kind not in "bifu":
                raise ValueError("Trace task metrics must be numeric values per world")
            row[f"task_{key}"] = values
        if self.rows and set(row) != set(self.rows[0]):
            raise ValueError("Trace metric names cannot change within one evaluation")
        self.rows.append(row)
        self.completed |= row["dones"]
        self.pending = None

    def discard_pending(self):
        """Drop an unmatched pre-action sample without changing completed rows."""
        discarded = self.pending is not None
        self.pending = None
        return discarded

    def retain_completed_steps(self, count):
        """Roll back reporting to an evaluator's fully committed vector-step prefix."""
        if type(count) is not int or not 0 <= count <= len(self.rows):
            raise ValueError("Committed trace prefix must be an existing nonnegative step count")
        discarded_rows = len(self.rows) - count
        discarded_pending = self.discard_pending()
        del self.rows[count:]
        self.completed = np.zeros(self.num_envs, dtype=bool)
        for row in self.rows:
            self.completed |= row["dones"]
        return discarded_pending, discarded_rows

    def save(self, path, evaluation, *, allow_empty=False):
        if self.pending is not None or (not self.rows and not allow_empty):
            raise ValueError("Trace must contain at least one complete control step")
        path = Path(path)
        if path.suffix.lower() != ".npz":
            raise ValueError("Evaluation trace must use an .npz filename")
        arrays = {name: np.stack([row[name] for row in self.rows]) for name in self.rows[0]} if self.rows else {}
        checkpoint = evaluation.get("checkpoint_metadata") or {}
        digest = checkpoint.get("validated_checkpoint_sha256")
        if evaluation["controller"] in ("teacher", "student") and (
            not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("Learned-policy trace requires the exact validated checkpoint SHA-256")
        metadata = {
            "schema_version": 2 if self.control_mode == "physical_grasp" else 1,
            "format": "isaaclab_suturebot.evaluation_trace",
            "control_contract": control_contract(self.control_mode),
            "steps": len(self.rows),
            "num_envs": self.num_envs,
            "checkpoint_sha256": digest,
            "evaluation": evaluation,
            "array_schema": {
                key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()
            },
            "conventions": {
                "axes": "all arrays: [control_step, world, ...]",
                "state_timing": "needle/target/velocity/tip/teacher_state/time/reset_count before executed_actions",
                "pose": "world metres followed by quaternion xyzw",
                "needle_velocity": "source world linear m/s then angular rad/s",
                "teacher_state": f"actual {teacher_dimension(self.control_mode)}D environment teacher_state group, including configured action-history masking",
                "executed_actions": (
                    "six world-frame gripper servo increments plus incremental jaw opening; clipped [-1,1]"
                    if self.control_mode == "physical_grasp"
                    else "six Cartesian servo increments after the configured [-1,1] action clipping"
                ),
                "outcome_timing": "rewards/dones/timeouts/task_* after the step; task metrics preserved before auto-reset",
                "first_episode_mask": "true through first terminal transition inclusive; false for all later auto-reset episodes",
                "missing_metric": "NaN or infinity in task error/clearance arrays preserves the original diagnostic value",
                "images": "none stored; tracing does not request any additional rendering",
            },
        }
        encoded = json.dumps(metadata, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays, metadata_json=np.asarray(encoded))
        return {
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
            "schema_version": 2 if self.control_mode == "physical_grasp" else 1,
            "steps": len(self.rows),
            "num_envs": self.num_envs,
        }
