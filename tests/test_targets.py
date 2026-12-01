"""The stitch targets: their geometry, and that every stitch of the range crosses both walls of the wound."""

from dataclasses import replace

import numpy as np

from isaaclab_suturebot.tasks.needle_insertion.mdp.progress import PASSAGES
from isaaclab_suturebot.tasks.needle_insertion.mdp.targets import MAX_SHIFT_M, MIN_BITE_M, stitch_points


def test_stitches_shift_along_the_wound_and_keep_their_direction():
    middle, across = np.array([0.01, -0.05]), np.array([0.6, 0.8])
    points = stitch_points(middle, across, np.array([0.0, 0.002]), np.array([0.01, 0.008]))
    assert np.allclose(points[0], [middle - 0.005 * across, middle + 0.005 * across])
    assert np.allclose(np.linalg.norm(points[:, 1] - points[:, 0], axis=-1), [0.01, 0.008])
    shift = points[1].mean(0) - middle
    assert np.isclose(np.linalg.norm(shift), 0.002) and np.isclose(shift @ across, 0.0)


def test_the_corners_of_the_range_are_stitches_across_the_wound():
    from newton_solver_suturebot import SutureSceneConfig, suture_world

    config = SutureSceneConfig.needle_grasp(device="cpu")
    entry, exit_point = np.asarray(config.entry_xy), np.asarray(config.exit_xy)
    length = np.linalg.norm(exit_point - entry)
    shifts, bites = np.array([-MAX_SHIFT_M, MAX_SHIFT_M] * 2), np.array([length] * 2 + [MIN_BITE_M] * 2)
    for xy in stitch_points((entry + exit_point) / 2, (exit_point - entry) / length, shifts, bites):
        # The solver plans the stitch of a scene between its entry and its exit.
        world, _ = suture_world(replace(config, entry_xy=tuple(xy[0]), exit_xy=tuple(xy[1])))
        assert world.plan.expected_passages == PASSAGES
