"""Optional feed-forward distillation from actual captured student observations.

Replay is training-only. Model checkpoints intentionally omit the potentially
large CPU rings and cannot resume training with empty replacement buffers.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import torch
from tensordict import TensorDict

from isaaclab_suturebot.tasks.agents import BoundedTeacherDistillation


def encode_rendered_pixels(pixels):
    """Accept only the exact float32 uint8/255 contract used by SutureEnv."""
    if pixels.dtype != torch.float32 or pixels.ndim != 4:
        raise ValueError("Replay images must be float32 [batch, channels, height, width]")
    encoded = pixels.detach().mul(255).round().to(torch.uint8)
    restored = encoded.to(torch.float32).div_(255)
    if not torch.equal(pixels.contiguous().view(torch.int32), restored.contiguous().view(torch.int32)):
        raise ValueError(
            "Replay images must roundtrip exactly through uint8/255; arbitrary float images are unsupported"
        )
    return encoded.cpu()


def _inclusive_intervals(values):
    """Compress exact integer coverage without filling gaps or merging episodes."""
    intervals = []
    for value in sorted(set(values)):
        if intervals and value == intervals[-1][1] + 1:
            intervals[-1][1] = value
        else:
            intervals.append([value, value])
    return intervals


class TransitionRing:
    """Fixed-capacity CPU records, preserving each complete temporal image stack."""

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.total_seen = 0
        self.tensors = {}

    def append(self, records):
        count = records["labels"].shape[0]
        if count < 1 or any(value.device.type != "cpu" or value.shape[0] != count for value in records.values()):
            raise ValueError("Replay records must have matching nonempty CPU batch dimensions")
        if not self.tensors:
            self.tensors = {
                key: torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype, device="cpu")
                for key, value in records.items()
            }
        if self.tensors.keys() != records.keys() or any(
            self.tensors[key].shape[1:] != value.shape[1:] or self.tensors[key].dtype != value.dtype
            for key, value in records.items()
        ):
            raise ValueError("Replay record shape, groups or dtype changed")
        self.total_seen += count
        # Keep only the last capacity records if an unusually large batch arrives.
        retained = min(count, self.capacity)
        start = self.cursor + count - retained
        indices = (torch.arange(retained) + start) % self.capacity
        for key, value in records.items():
            self.tensors[key].index_copy_(0, indices, value[-retained:])
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, count, generator):
        if self.size == 0:
            raise ValueError("Cannot sample an empty replay ring")
        indices = torch.randint(self.size, (count,), generator=generator)
        return {key: value.index_select(0, indices) for key, value in self.tensors.items()}

    @property
    def allocated_bytes(self):
        return sum(value.numel() * value.element_size() for value in self.tensors.values())

    def provenance_summary(self):
        """Summarize retained records only, without reading images or changing RNG.

        Episode identifiers and steps describe pre-action observations. A done
        flag belongs to the action following that observation; it does not
        distinguish success, failure or timeout. Ring overwrite can remove an
        episode's beginning or its terminal record.
        """
        summary = {
            "retained_records": self.size,
            "records_seen": self.total_seen,
            "overwritten_records": self.total_seen - self.size,
            "transition_id_range_inclusive": None,
            "teacher_fraction_range": None,
            "capture_update_range_inclusive": None,
            "retained_done_records": 0,
            "worlds": [],
        }
        if not self.size:
            return summary
        # Partly filled rings occupy [0:size]; full rings occupy every slot,
        # irrespective of the cursor. Only small CPU provenance arrays are read.
        keys = ("transition_id", "env_id", "episode_id", "episode_step", "done", "teacher_fraction", "update_index")
        columns = {key: self.tensors[key][: self.size].tolist() for key in keys}
        for key, output in (
            ("transition_id", "transition_id_range_inclusive"),
            ("teacher_fraction", "teacher_fraction_range"),
            ("update_index", "capture_update_range_inclusive"),
        ):
            summary[output] = [min(columns[key]), max(columns[key])]
        grouped = defaultdict(lambda: defaultdict(list))
        for world, episode, step, done in zip(
            columns["env_id"], columns["episode_id"], columns["episode_step"], columns["done"], strict=True
        ):
            grouped[world][episode].append((step, done))
        for world, episodes in sorted(grouped.items()):
            world_summary = {"env_id": world, "retained_records": 0, "retained_done_records": 0, "episodes": []}
            for episode, records in sorted(episodes.items()):
                steps, dones = zip(*records, strict=True)
                done_steps = [step for step, done in records if done]
                world_summary["episodes"].append(
                    {
                        "episode_id": episode,
                        "retained_records": len(records),
                        "unique_episode_steps": len(set(steps)),
                        "episode_step_intervals_inclusive": _inclusive_intervals(steps),
                        "done_step_intervals_inclusive": _inclusive_intervals(done_steps),
                        "retained_done_records": sum(dones),
                    }
                )
                world_summary["retained_records"] += len(records)
                world_summary["retained_done_records"] += sum(dones)
            summary["worlds"].append(world_summary)
            summary["retained_done_records"] += world_summary["retained_done_records"]
        return summary


class ReplayTeacherDistillation(BoundedTeacherDistillation):
    """Uniform 50:50 expert/recent replay for the existing feed-forward student.

    Expert records are captured only while the executed guidance coefficient is
    exactly one. That ring freezes permanently when assistance first decreases.
    Recent records include all completed rollout steps. Neither buffer contains
    privileged observation groups; clean bounded teacher actions are labels.
    """

    def __init__(
        self,
        *args,
        replay_expert_capacity=2048,
        replay_recent_capacity=2048,
        replay_batches=32,
        replay_batch_size=32,
        replay_seed=42,
        **kwargs,
    ):
        for name, value in (("batches", replay_batches), ("batch size", replay_batch_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Replay {name} must be a positive integer")
        if replay_batch_size % 2:
            raise ValueError("Replay batch size must be even for equal expert/recent sampling")
        if isinstance(replay_seed, bool) or not isinstance(replay_seed, int) or replay_seed < 0:
            raise ValueError("Replay seed must be a nonnegative integer")
        self.expert_replay = TransitionRing(replay_expert_capacity)
        self.recent_replay = TransitionRing(replay_recent_capacity)
        super().__init__(*args, **kwargs)
        if self.student.is_recurrent or self.teacher.is_recurrent:
            raise ValueError("Replay distillation supports feed-forward models only")
        if self.is_multi_gpu:
            raise ValueError("Replay distillation currently supports a single learner device only")
        self.image_groups = tuple(getattr(self.student, "obs_groups_2d", ()))
        self.vector_groups = tuple(self.student.obs_groups)
        self.student_groups = self.image_groups + self.vector_groups
        if self.image_groups != ("stereo_rgb",) or self.vector_groups not in ((), ("proprioception",)):
            raise ValueError("Replay supports only stereo_rgb and the explicit optional proprioception student group")
        self.replay_batches = replay_batches
        self.replay_batch_size = replay_batch_size
        self.replay_seed = replay_seed
        self.replay_generator = torch.Generator(device="cpu").manual_seed(replay_seed)
        self.expert_frozen = False
        self.captured_transitions = 0
        self.sampled_batches = 0
        self._pending_fraction = None
        self._teacher_sha256 = None
        self._episode_ids = torch.zeros(self.storage.num_envs, dtype=torch.int64)
        self._episode_steps = torch.zeros_like(self._episode_ids)
        self.teacher.requires_grad_(False)

    def act(self, obs):
        self._pending_fraction = float(self.teacher_fraction)
        return super().act(obs)

    def _teacher_digest(self):
        result = hashlib.sha256()
        result.update(json.dumps({"groups": self.teacher.obs_groups}, sort_keys=True).encode())
        for key, value in sorted(self._raw_teacher.state_dict().items()):
            result.update(key.encode())
            result.update(str(value.dtype).encode())
            result.update(str(tuple(value.shape)).encode())
            result.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return result.hexdigest()

    def process_env_step(self, obs, rewards, dones, extras):
        # self.transition.observations is the state BEFORE the executed action.
        # The obs argument is the next state, possibly already selectively reset.
        previous = self.transition.observations
        if previous is None or self._pending_fraction is None:
            raise ValueError("Replay capture requires act() before a completed environment step")
        fraction = self._pending_fraction
        if not 0 <= fraction <= 1:
            raise ValueError("Replay requires a finite teacher guidance coefficient in [0, 1]")
        if fraction < 1:
            self.expert_frozen = True
        if self._teacher_sha256 is None:
            self._teacher_sha256 = self._teacher_digest()
        records = {key: encode_rendered_pixels(previous[key]) for key in self.image_groups}
        for key in self.vector_groups:
            value = previous[key].detach().cpu()
            if value.dtype != torch.float32 or value.ndim != 2 or not value.isfinite().all().item():
                raise ValueError("Replay command observations must be finite float32 vectors")
            records[key] = value
        labels = self.transition.privileged_actions.detach().cpu().to(torch.float32)
        if not labels.isfinite().all().item():
            raise ValueError("Replay teacher labels must be finite")
        count = labels.shape[0]
        if count != self.storage.num_envs or labels.ndim != 2:
            raise ValueError("Replay labels must have one vector for each physical environment")
        finished = dones.detach().cpu().reshape(-1).to(torch.bool)
        if len(finished) != count:
            raise ValueError("Replay reset flags must match the environment count")
        labels = labels.clamp(-1, 1)
        executed = self.transition.actions.detach().cpu().to(torch.float32).clamp(-1, 1)
        if executed.shape != labels.shape or not executed.isfinite().all().item():
            raise ValueError("Replay executed actions must be finite and match the teacher label shape")
        if fraction == 1 and not torch.equal(executed, labels):
            raise ValueError("Teacher-only replay capture requires executed actions equal to clean bounded labels")
        records.update(
            labels=labels,
            executed_actions=executed,
            transition_id=torch.arange(self.captured_transitions, self.captured_transitions + count, dtype=torch.int64),
            env_id=torch.arange(count, dtype=torch.int64),
            episode_id=self._episode_ids.clone(),
            episode_step=self._episode_steps.clone(),
            done=finished,
            teacher_fraction=torch.full((count,), fraction, dtype=torch.float32),
            update_index=torch.full((count,), self.num_updates, dtype=torch.int64),
        )
        if fraction == 1 and not self.expert_frozen:
            self.expert_replay.append(records)
        self.recent_replay.append(records)
        self.captured_transitions += count
        self._episode_steps += 1
        self._episode_ids += finished.to(torch.int64)
        self._episode_steps[finished] = 0
        super().process_env_step(obs, rewards, dones, extras)
        self._pending_fraction = None

    def sample_replay_batch(self):
        """Return student inputs and labels, plus separate audit-only provenance."""
        if self.expert_replay.size == 0 or self.recent_replay.size == 0:
            raise ValueError("Replay needs captured teacher-only transitions; start with a positive guidance warmup")
        half = self.replay_batch_size // 2
        expert = self.expert_replay.sample(half, self.replay_generator)
        recent = self.recent_replay.sample(half, self.replay_generator)
        order = torch.randperm(self.replay_batch_size, generator=self.replay_generator)
        merged = {key: torch.cat((expert[key], recent[key]))[order] for key in expert}
        provenance = {key: value for key, value in merged.items() if key not in (*self.student_groups, "labels")}
        provenance["is_expert"] = torch.cat((torch.ones(half, dtype=torch.bool), torch.zeros(half, dtype=torch.bool)))[
            order
        ]
        values = {}
        for key in self.student_groups:
            value = merged[key].to(device=self.device, dtype=torch.float32)
            values[key] = value.div_(255) if key in self.image_groups else value
        observations = TensorDict(values, batch_size=[self.replay_batch_size], device=self.device)
        labels = merged["labels"].to(self.device)
        self.sampled_batches += 1
        return observations, labels, provenance

    def update(self):
        fraction = float(self.teacher_fraction)
        if self.expert_replay.size == 0 or self.recent_replay.size == 0:
            raise ValueError("Replay needs captured teacher-only transitions; start with a positive guidance warmup")
        self.train_mode()
        self.teacher.requires_grad_(False)
        total_loss = 0.0
        for _ in range(self.replay_batches):
            observations, labels, _ = self.sample_replay_batch()
            with torch.amp.autocast(
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                prediction = self.student(observations)
                loss = self.loss_fn(prediction, labels)
            self.optimizer.zero_grad()
            loss.backward()
            if self.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
            self.optimizer.step()
            total_loss += float(loss.detach())
        # Preserve ordinary selected-vector normalization on actual current states.
        # Pure stereo has no active normalizer, so it remains unchanged.
        self.student.update_normalization(self.storage.observations.flatten(0, 1))
        self.storage.clear()
        self.num_updates += 1
        return {
            "behavior": total_loss / self.replay_batches,
            "teacher_fraction": fraction,
            "replay_expert_size": float(self.expert_replay.size),
            "replay_recent_size": float(self.recent_replay.size),
            "replay_expert_sample_fraction": 0.5,
        }

    def replay_metadata(self):
        return {
            "schema_version": 1,
            "algorithm": "uniform_expert_recent_feed_forward_replay",
            "configuration": {
                "replay_expert_capacity": self.expert_replay.capacity,
                "replay_recent_capacity": self.recent_replay.capacity,
                "replay_batches": self.replay_batches,
                "replay_batch_size": self.replay_batch_size,
                "replay_seed": self.replay_seed,
            },
            "student_observation_groups": list(self.student_groups),
            "image_encoding": "exact float32 uint8/255 roundtrip, full temporal channel stack",
            "teacher_weights_sha256": self._teacher_sha256,
            "expert_capture_condition": "executed teacher_fraction == 1; permanently frozen at first smaller coefficient",
            "expert_frozen": self.expert_frozen,
            "expert_records": self.expert_replay.size,
            "recent_records": self.recent_replay.size,
            "captured_world_transitions": self.captured_transitions,
            "sampled_batches": self.sampled_batches,
            "retained_provenance": {
                "schema_version": 1,
                "scope": "exact retained episode-step coverage; not geometric phase or task-success evidence",
                "episode_numbering": "zero-based per world, advanced only by observed done flags",
                "done_semantics": "completed action ended an episode; includes success, failure and timeout",
                "expert": self.expert_replay.provenance_summary(),
                "recent": self.recent_replay.provenance_summary(),
                "observed_done_count_by_world": self._episode_ids.tolist(),
                "next_episode_step_by_world": self._episode_steps.tolist(),
            },
            "allocated_cpu_bytes": self.expert_replay.allocated_bytes + self.recent_replay.allocated_bytes,
            "expert_sample_fraction": 0.5,
            "buffers_embedded": False,
            "full_training_resume_supported": False,
            "restart": "primary teacher checkpoint plus explicit prior-student weights-only initialization and fresh guidance",
            "scope": "training replay only; no teacher state or replay provenance in student inference inputs",
        }

    def save(self):
        payload = super().save()
        payload["replay_distillation"] = self.replay_metadata()
        return payload

    def load(self, loaded_dict, load_cfg, strict):
        default_teacher_load = load_cfg is None and any("actor_state_dict" in key for key in loaded_dict)
        resume = (load_cfg is None and not default_teacher_load) or (
            load_cfg is not None and (load_cfg.get("iteration") or load_cfg.get("optimizer"))
        )
        if resume:
            raise ValueError(
                "Replay distillation cannot resume optimizer/iteration without replay buffers. "
                "Use a primary teacher checkpoint and explicit student weights-only initialization."
            )
        if self.captured_transitions:
            raise ValueError("Cannot change models after replay capture; create a fresh algorithm for initialization")
        return super().load(loaded_dict, load_cfg, strict)
