"""Physical image checks: stereo disparity, live state updates and world isolation."""

import copy
import os

import numpy as np
import pytest

from isaaclab_suturebot.rendering import StereoCamera, StereoRenderer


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


def test_camera_requires_stereo_baseline():
    geometry, _ = _scene()
    camera = StereoCamera.auto_view(geometry["tissue_rest_positions"])
    same_pose = np.repeat(camera.poses[:1], 2, axis=0)
    with pytest.raises(ValueError, match="baseline"):
        StereoCamera(same_pose, camera.intrinsics, camera.width, camera.height, "test")


def test_auto_camera_distance_scale_preserves_stereo_geometry():
    geometry, _ = _scene()
    points = geometry["tissue_rest_positions"]
    original = StereoCamera.auto_view(points, width=192, height=144)
    closer = StereoCamera.auto_view(points, width=192, height=144, distance_scale=0.65)
    target = (points.min(0) + points.max(0)) / 2
    np.testing.assert_allclose(
        closer.poses[:, :3].mean(0) - target,
        0.65 * (original.poses[:, :3].mean(0) - target),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        closer.poses[1, :3] - closer.poses[0, :3], original.poses[1, :3] - original.poses[0, :3], atol=1e-8
    )
    np.testing.assert_array_equal(closer.poses[:, 3:], original.poses[:, 3:])
    np.testing.assert_array_equal(closer.intrinsics, original.intrinsics)
    assert "distance_scale=0.65" in closer.provenance
    for invalid in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and positive"):
            StereoCamera.auto_view(points, distance_scale=invalid)


def test_fitted_camera_preserves_native_pair_and_cv_axis_conversion():
    from isaaclab_suturebot.data import load_recording

    recording = load_recording()
    camera = StereoCamera.from_recording(recording, width=160, height=120)
    assert "fitted" in camera.provenance and "not rectified" in camera.provenance
    for eye, name in enumerate(("left", "right")):
        source = recording.camera_transform(name, 4)
        np.testing.assert_allclose(camera.poses[eye, :3], source[:3, 3], atol=1e-7)
        # OpenGL -Z and OpenCV +Z represent the same forward optical ray.
        import warp as wp

        forward = np.asarray(wp.quat_rotate(wp.quat(camera.poses[eye, 3:]), wp.vec3(0, 0, -1)))
        np.testing.assert_allclose(forward, source[:3, 2], atol=1e-6)
        np.testing.assert_allclose(camera.intrinsics[eye], recording.camera_intrinsics(name, (160, 120)), atol=1e-5)
    with pytest.raises(ValueError, match="support"):
        StereoCamera.from_recording(recording, frame=0)
    registration = np.linalg.inv(np.asarray(recording.manifest["phantom"]["T_world_from_native"]))
    native_camera = StereoCamera.from_recording(recording, world_from_recording=registration)
    expected = registration @ recording.camera_transform("left", 4)
    np.testing.assert_allclose(native_camera.poses[0, :3], expected[:3, 3], atol=1e-7)
    np.testing.assert_array_equal(native_camera.world_from_recording, registration)


@pytest.mark.integration
def test_live_stereo_world_isolation(tmp_path):
    geometry, observations = _scene()
    renderer = StereoRenderer(
        geometry, 2, width=64, height=48, device=os.getenv("SUTUREBOT_TEST_DEVICE", "cpu"), appearance="minimal"
    )
    original = renderer.render(observations)
    assert original.shape == (2, 2, 48, 64, 3)
    assert original.dtype == np.uint8
    assert np.array_equal(original[0], original[1])
    assert np.mean(np.abs(original[0, 0].astype(float) - original[0, 1])) > 0.5
    assert np.count_nonzero(renderer.depth()[0] > 0) > 500
    moved = copy.deepcopy(observations)
    moved[0]["needle_pose"][0] += 0.01
    needle_image = renderer.render(moved)
    assert np.count_nonzero(original[0] != needle_image[0]) > 20
    assert np.array_equal(original[1], needle_image[1])
    moved[0]["tissue_positions"][2, 2] += 0.01
    tissue_image = renderer.render(moved)
    assert np.count_nonzero(needle_image[0] != tissue_image[0]) > 100
    assert np.array_equal(original[1], tissue_image[1])
    renderer.save_preview(moved, tmp_path / "stereo.png")
