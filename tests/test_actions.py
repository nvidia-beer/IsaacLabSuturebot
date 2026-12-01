"""The task's hybrid-relative tool action."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab_suturebot.tasks.needle_insertion.mdp.actions import frame_targets


def _poses(rng, count):
    quats = rng.normal(size=(count, 4))
    return np.concatenate((rng.normal(size=(count, 3)), quats / np.linalg.norm(quats, axis=-1, keepdims=True)), axis=1)


def test_no_move_holds_the_commanded_pose():
    start = torch.from_numpy(_poses(np.random.default_rng(0), 3))
    targets = frame_targets(start, torch.zeros(3, 6, dtype=torch.float64), 4)
    assert targets.shape == (4, 3, 7)
    assert torch.allclose(targets, start.expand(4, 3, 7))


def test_position_moves_in_the_fixed_frame_and_orientation_turns_in_the_tool_frame():
    rng = np.random.default_rng(1)
    start, moves = _poses(rng, 5), rng.uniform(-0.1, 0.1, size=(5, 6))
    targets = frame_targets(torch.from_numpy(start), torch.from_numpy(moves), 4).numpy()
    for frame in range(4):
        part = (frame + 1) / 4
        assert np.allclose(targets[frame, :, :3], start[:, :3] + part * moves[:, :3])
        expected = Rotation.from_quat(start[:, 3:]) * Rotation.from_rotvec(part * moves[:, 3:])
        assert np.allclose(Rotation.from_quat(targets[frame, :, 3:]).as_matrix(), expected.as_matrix())
