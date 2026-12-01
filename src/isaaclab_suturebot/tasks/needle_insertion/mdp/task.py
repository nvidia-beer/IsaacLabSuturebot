"""Suture-world quantities shared by the observation, reward, termination, curriculum and event terms.

The solver observes every world once per step (``SolverSuture.observe``). :func:`suture_state` keeps that observation
until the worlds step or are put back, so every term of a step reads the same accepted state. Poses (xyz, xyzw) and
positions are relative to the place of the environment's world [m].

The terms import the Newton manager when they run: the task's configuration loads before the runtime starts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

HELD_FORCE_N = 1.0e-5
"""Normal force of a jaw on the needle that counts as contact [N]; the scripted procedure's ``contact_force_n``."""
DROP_SECONDS = 0.25
"""Time for which neither the jaws nor the tissue hold the needle before it counts as dropped [s]; the scripted
procedure's ``contact_loss_seconds``."""

VALUES = (
    "needle_pose",
    "needle_velocity",
    "tip_position",
    "gripper_pose",
    "gripper_velocity",
    "gripper_target_pose",
    "jaw_position_rad",
    "jaw_target_rad",
    "needle_relative_pose",
    "jaw_contact_normal_force_n",
    "jaw_needle_contact_count",
    "engaged_track_length_m",
    "thread_positions",
    "entry_position",
    "exit_position",
)
FLAGS = ("gripper_target_limited",)


def env_indices(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    """The managers pass ``None`` or ``slice(None)`` for all environments."""
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return env_ids


def _event_position(events: list[dict], kind: str, last: bool) -> list[float]:
    """Where the first or last event of ``kind`` happened [m], or NaN without one."""
    positions = [event["position_m"] for event in events if event["kind"] == kind]
    return positions[-1 if last else 0] if positions else [np.nan] * 3


def world_observation() -> dict:
    """The solver's observation of every world, relative to its place.

    ``entry_position`` and ``exit_position`` (worlds, 3) are where the tip first went into the tissue and where it
    last came out, NaN before it did.
    """
    from isaaclab_suturebot.physics import NewtonSutureManager

    solver = NewtonSutureManager.solver
    observed = solver.observe()
    origins = solver.origins
    for name in ("needle_pose", "gripper_pose", "gripper_target_pose"):
        observed[name] = np.concatenate((observed[name][:, :3] - origins, observed[name][:, 3:]), axis=1)
    observed["tip_position"] = observed["tip_position"] - origins
    observed["thread_positions"] = observed["thread_positions"] - origins[:, None]
    events = observed["interaction_events"]
    observed["entry_position"] = np.array([_event_position(e, "entry", last=False) for e in events]) - origins
    observed["exit_position"] = np.array([_event_position(e, "exit", last=True) for e in events]) - origins
    return observed


def suture_state(env: ManagerBasedRLEnv) -> dict[str, torch.Tensor]:
    """This step's observation of every world as tensors on the environment's device, read once per step."""
    from isaaclab_suturebot.physics import NewtonSutureManager

    key = (NewtonSutureManager.frames, NewtonSutureManager.resets)
    cached = getattr(env, "_suture_state", None)
    if cached is None or cached[0] != key:
        observed = world_observation()
        progress = observed["task_progress"]
        values = {name: observed[name] for name in VALUES}
        values["passages"] = [item["passages"] for item in progress]
        flags = {name: observed[name] for name in FLAGS}
        flags.update(
            tip_in_tissue=[item["tip_in_tissue"] for item in progress],
            running=[status == "running" for status in observed["status"]],
        )
        tensors = {name: torch.tensor(np.asarray(v, dtype=np.float32), device=env.device) for name, v in values.items()}
        tensors.update({name: torch.tensor(np.asarray(v, dtype=bool), device=env.device) for name, v in flags.items()})
        cached = env._suture_state = (key, tensors)
    return cached[1]


def needle_held(state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Whether both jaws touch the needle."""
    touching = (state["jaw_needle_contact_count"] > 0) & (state["jaw_contact_normal_force_n"] > HELD_FORCE_N)
    return touching.all(dim=-1)


def needle_in_tissue(state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Whether the tissue holds the needle: its tip is in tissue or a length of its track is engaged."""
    return state["tip_in_tissue"] | (state["engaged_track_length_m"] > 0)
