"""Physical-scale presentation meshes and actual live stereo world isolation."""

import copy
import json

import newton
import numpy as np
import pytest
import warp as wp

from isaaclab_suturebot.rendering import StereoRenderer
from isaaclab_suturebot.surgical_render import SurgicalRenderScene, tube_triangles, tube_vertices


def _scene():
    vertices = np.array([[-0.02, -0.02, 0], [0.02, -0.02, 0], [0.02, 0.02, 0], [-0.02, 0.02, 0]], np.float32)
    geometry = {
        "tissue_rest_positions": vertices,
        "tissue_triangles": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
        "needle_centerline": np.array([[-0.008, 0, 0], [0, 0, 0.005], [0.008, 0, 0]], np.float32),
        "needle_radius": 0.0008,
    }
    observations = [
        {"tissue_positions": vertices.copy(), "needle_pose": np.array([0, 0, 0.007, 0, 0, 0, 1], np.float32)}
        for _ in range(2)
    ]
    return geometry, observations


def test_tube_keeps_physical_radius_and_smooth_frames_across_vertical_basis_threshold():
    # This smooth curve crosses |tangent.z|=.9 with nonzero x and y: a
    # threshold-dependent Cartesian frame would twist adjacent rings sharply.
    z = np.linspace(0.85, 0.95, 61)
    tangent = np.column_stack((np.sqrt(1 - z * z) * np.cos(0.65), np.sqrt(1 - z * z) * np.sin(0.65), z))
    centerline = np.cumsum(tangent * 0.0003, axis=0)
    lines = np.stack((centerline, centerline + [0.01, -0.02, 0.003]))
    original = lines.copy()
    radius, sides = 0.00015, 8
    rings = tube_vertices(lines, radius, sides).reshape(2, len(centerline), sides, 3)
    offset = rings - lines[:, :, None]
    np.testing.assert_allclose(np.linalg.norm(offset, axis=-1), radius, atol=3e-9, rtol=0)
    directions = offset[:, :, 0] / np.linalg.norm(offset[:, :, 0], axis=-1, keepdims=True)
    assert np.min(np.sum(directions[:, 1:] * directions[:, :-1], axis=-1)) > 0.999
    np.testing.assert_allclose(
        rings[1] - rings[0], np.broadcast_to([0.01, -0.02, 0.003], rings[0].shape), atol=4e-9, rtol=0
    )
    np.testing.assert_array_equal(lines, original)


def test_tube_topology_is_outward_wound_with_only_two_open_boundary_rings():
    count, sides = 4, 6
    points = np.column_stack((np.arange(count) * 0.002, np.zeros((count, 2))))
    vertices = tube_vertices(points[None], 0.00015, sides)[0]
    faces = tube_triangles(count, sides)
    assert faces.shape == (2 * (count - 1) * sides, 3)
    assert len(np.unique(faces)) == count * sides
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, incidences = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.count_nonzero(incidences == 1) == 2 * sides
    assert np.all(incidences <= 2)
    triangle = vertices[faces]
    normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    radial = triangle.mean(axis=1)
    radial[:, 0] = 0
    assert np.all(np.sum(normals * radial, axis=1) > 0)


@pytest.mark.parametrize("radius,sides", [(0, 8), (-1, 8), (np.nan, 8), (np.inf, 8), (0.1, 2), (0.1, 3.5)])
def test_invalid_tube_parameters_fail(radius, sides):
    with pytest.raises(ValueError):
        tube_vertices(np.array([[[0, 0, 0], [0.001, 0, 0]]]), radius, sides)


def test_degenerate_or_nonfinite_tube_geometry_fails():
    for points in (np.zeros((1, 2, 3)), np.zeros((1, 1, 3)), np.full((1, 2, 3), np.nan), np.zeros((2, 3))):
        with pytest.raises(ValueError):
            tube_vertices(points, 0.00015)
    for count, sides in ((1, 8), (4, 2), (4.0, 8), (4, True)):
        with pytest.raises(ValueError):
            tube_triangles(count, sides)


@pytest.mark.integration
def test_surgical_generic_renderer_uses_live_state_and_isolates_worlds(tmp_path):
    geometry, observations = _scene()
    renderer = StereoRenderer(geometry, 2, width=64, height=48, device="cpu", appearance="surgical")
    initial = renderer.render(observations)
    assert initial.shape == (2, 2, 48, 64, 3)
    assert initial.dtype == np.uint8
    np.testing.assert_array_equal(initial[0], initial[1])
    assert np.mean(np.abs(initial[0, 0].astype(float) - initial[0, 1])) > 0.5
    assert np.count_nonzero(renderer.depth()[0] > 0) > 1000
    np.testing.assert_array_equal(renderer.render(observations), initial)
    changed = copy.deepcopy(observations)
    changed[0]["needle_pose"][0] += 0.009
    moved = renderer.render(changed)
    assert np.count_nonzero(moved[0] != initial[0]) > 20
    np.testing.assert_array_equal(moved[1], initial[1])
    changed[0]["tissue_positions"][2, 2] += 0.008
    deformed = renderer.render(changed)
    assert np.count_nonzero(deformed[0] != moved[0]) > 100
    np.testing.assert_array_equal(deformed[1], initial[1])
    metadata = json.loads(json.dumps(renderer.scene_metadata(), allow_nan=False))
    assert metadata["full_robot_arms"] is False
    assert metadata["thread"] is None
    assert renderer.appearance_metadata() == {"mode": "surgical", "version": 1}
    renderer.save_preview(changed, tmp_path / "surgical_generic.png")


def test_tool_pose_metadata_is_serializable_and_privileged_fields_do_not_move_tools():
    geometry, observations = _scene()
    geometry.update(ready_pose=observations[0]["needle_pose"], insertion_plan={}, exit_position=np.array([0.008, 0, 0]))
    builder = newton.ModelBuilder(up_axis="Z")
    scene = SurgicalRenderScene(builder, geometry, 2, "cpu")
    model = builder.finalize(device="cpu")
    state = model.state()
    positions = np.stack([item["tissue_positions"] for item in observations])
    poses = np.stack([item["needle_pose"] for item in observations])
    scene.update(state, observations, positions, poses)
    before = state.body_q.numpy().copy()
    metadata = json.loads(json.dumps(scene.metadata(), allow_nan=False))
    grasp = metadata["tool_placement"]
    pose = grasp["needle_from_wrist_yaw_xyzw"]
    transform = wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:]))
    point = np.asarray(wp.transform_point(transform, wp.vec3(0, 0.006, 0)))
    np.testing.assert_allclose(point, grasp["needle_local_grasp_point_m"], atol=2e-9)
    assert len(metadata["tools"]) == 2
    poisoned = copy.deepcopy(observations)
    for observation in poisoned:
        observation.update(
            exit_position=np.full(3, np.nan), target_pose=np.full(7, 1e6), action=np.full(6, np.nan), success=True
        )
    scene.update(state, poisoned, positions, poses)
    np.testing.assert_array_equal(state.body_q.numpy(), before)
    changed = poses.copy()
    changed[0, 0] += 0.01
    scene.update(state, poisoned, positions, changed)
    after = state.body_q.numpy()
    np.testing.assert_array_equal(after[scene.forceps_indices], before[scene.forceps_indices])
    np.testing.assert_array_equal(after[scene.body_indices[1]], before[scene.body_indices[1]])
    np.testing.assert_array_equal(after[scene.body_indices[0]], changed[0])
