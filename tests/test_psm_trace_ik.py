"""Offline reachability must preserve frames, bounds, and first-episode provenance."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

spec = importlib.util.spec_from_file_location(
    "psm_trace_ik", Path(__file__).parents[1] / "scripts/check_psm_trace_ik.py"
)
ik = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ik)


@pytest.mark.parametrize("roll", [0, -90, -135, 180])
def test_assumed_grasp_has_a_real_shaft_point_and_transverse_tangent(roll):
    theta = np.linspace(0, 1, 12)
    points = np.c_[0.01 * np.cos(theta), 0.01 * np.sin(theta), np.zeros_like(theta)]
    transform, point, tangent = ik.assumed_grasp(
        points, [0, 0, 1], fraction=0.75, grip_distance=0.006, roll_degrees=roll
    )
    np.testing.assert_allclose(transform[:3, :3] @ point + transform[:3, 3], [0, 0.006, 0], atol=1e-14)
    np.testing.assert_allclose(transform[:3, :3] @ tangent, [0, 0, 1], atol=1e-14)
    np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-14)
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1)
    needle_world = ik.pose_matrix([0.03, -0.04, 0.01, *Rotation.from_rotvec([0.2, 0.3, -0.4]).as_quat()])
    tool_world = needle_world @ np.linalg.inv(transform)
    np.testing.assert_allclose(tool_world @ transform, needle_world, atol=1e-14)


def synthetic_fk(values):
    result = np.eye(4)
    result[:3, 3] = values[:3]
    result[:3, :3] = Rotation.from_rotvec(values[3:]).as_matrix()
    return result


def test_full_pose_fit_solves_orientation_as_well_as_position():
    target = synthetic_fk(np.array([0.01, -0.005, 0.02, 0.1, 0.2, -0.3]))
    guess = np.zeros(6)
    result, position, orientation, _ = ik.solve_pose(synthetic_fk, target, guess, -np.ones(6), np.ones(6))
    assert position < 1e-7 and orientation < 1e-5
    np.testing.assert_allclose(synthetic_fk(result), target, atol=1e-6)
    assert not guess.any()


def test_infeasible_rotation_remains_failed_even_if_position_fits():
    target = synthetic_fk(np.array([0, 0, 0, 0.5, 0, 0]))
    q, position, orientation, _ = ik.solve_pose(synthetic_fk, target, np.zeros(6), np.full(6, -0.1), np.full(6, 0.1))
    assert position < 1e-7
    assert orientation > 0.39
    assert np.all(q >= -0.1) and np.all(q <= 0.1)


def write_trace(path, *, mask=None, success=True, recorded_steps=2, bad_pose=False):
    poses = np.zeros((3, 1, 7))
    poses[:, :, 6] = 1
    poses[2] = float("nan")  # Later auto-reset data must be excluded.
    if bad_pose:
        poses[0] = float("nan")
    metadata = {
        "evaluation": {
            "episodes": [{"steps": recorded_steps, "success": success, "failure": not success, "timeout": False}]
        }
    }
    np.savez_compressed(
        path,
        metadata_json=np.asarray(json.dumps(metadata)),
        first_episode_mask=np.asarray([[True], [True], [False]]) if mask is None else mask,
        needle_pose=poses,
        tip_position=np.zeros((3, 1, 3)),
        physical_time_s=np.array([[0], [1 / 60], [0]]),
    )


def test_first_episode_prefix_excludes_reset_states_and_resets_in_physical_time(tmp_path):
    path = tmp_path / "trace.npz"
    write_trace(path)
    _, poses, _, times, steps = ik.load_successful_trace(path, 0)
    assert poses.shape == (2, 7) and np.isfinite(poses).all()
    np.testing.assert_array_equal(steps, [0, 1])
    assert np.all(np.diff(times) > 0)


@pytest.mark.parametrize(
    "options",
    [
        {"mask": np.array([[True], [False], [True]])},
        {"success": False},
        {"recorded_steps": 3},
        {"bad_pose": True},
    ],
)
def test_invalid_or_unsuccessful_trace_cannot_be_reported_as_successful_source(tmp_path, options):
    path = tmp_path / "trace.npz"
    write_trace(path, **options)
    with pytest.raises(ValueError):
        ik.load_successful_trace(path, 0)
