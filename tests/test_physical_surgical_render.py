"""Independent-body rendering and view-dependent metal, without physics side effects."""

import copy

import newton
import numpy as np
import pytest
import warp as wp
from newton_solver_suturebot import NeedleGeometry

from isaaclab_suturebot.metal_render import resolve_metal_samples
from isaaclab_suturebot.physical_surgical_render import PhysicalSurgicalRenderScene
from isaaclab_suturebot.rendering import StereoRenderer
from isaaclab_suturebot.visual_scene import load_needle_visual


def _fixture():
    needle = NeedleGeometry.load()
    vertices = np.array([[-0.025, -0.025, 0], [0.025, -0.025, 0], [0.025, 0.025, 0], [-0.025, 0.025, 0]])
    bodies = np.array([[0.02, 0.01, 0.01, 0, 0, 0, 1], [0, 0, 0.01, 0, 0, 0, 1]])
    geometry = {
        "control_mode": "physical_grasp",
        "tissue_rest_positions": vertices,
        "tissue_triangles": np.array([[0, 1, 2], [0, 2, 3]]),
        "needle_centerline": needle.centerline,
        "needle_radius": needle.thickness,
        "needle_visual_asset": str(needle.asset_path),
        "needle_body_index": 1,
        "rigid_body_labels": ["other", "needle"],
        "rigid_body_rest_poses": bodies,
        "grippers": [],
        "thread_radius": 0.00015,
        "thread_point_count": 3,
        "ready_pose": bodies[1],
    }
    observation = {
        "tissue_positions": vertices.copy(),
        "needle_pose": bodies[1].copy(),
        "rigid_body_poses": bodies.copy(),
        "thread_positions": np.array([[-0.01, 0.01, 0.005], [0, 0.015, 0.002], [0.015, 0.01, 0.0002]]),
        "thread_diagnostics": {"accepted_steps": 10},
    }
    return geometry, [copy.deepcopy(observation) for _ in range(2)]


def test_original_needle_mesh_has_taper_and_unit_smooth_normals():
    from pxr import Usd

    geometry = NeedleGeometry.load()
    mesh = load_needle_visual().meshes[0]
    stage = Usd.Stage.Open(str(geometry.asset_path))
    prim = stage.GetPrimAtPath("/Needle/OriginalCAD")
    np.testing.assert_allclose(mesh.vertices, np.asarray(prim.GetAttribute("points").Get()), atol=1e-9)
    np.testing.assert_array_equal(mesh.triangles.reshape(-1), prim.GetAttribute("faceVertexIndices").Get())
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=2e-7)
    assert mesh.metallic == 1 and 0 < mesh.roughness < 0.3


def test_rendering_reads_all_bodies_and_never_attaches_needle_to_another_body():
    geometry, observations = _fixture()
    builder = newton.ModelBuilder()
    scene = PhysicalSurgicalRenderScene(builder, geometry, 2, "cpu")
    state = builder.finalize(device="cpu").state()
    positions = np.array([observation["tissue_positions"] for observation in observations])
    poses = np.array([observation["needle_pose"] for observation in observations])
    scene.update(state, observations, positions, poses)
    before = state.body_q.numpy().copy()
    observations[0]["rigid_body_poses"][0, 0] += 0.007
    original = copy.deepcopy(observations)
    scene.update(state, observations, positions, poses)
    after = state.body_q.numpy()
    np.testing.assert_array_equal(after[scene.body_indices[0, 1]], before[scene.body_indices[0, 1]])
    np.testing.assert_array_equal(after[scene.body_indices[1]], before[scene.body_indices[1]])
    assert after[scene.body_indices[0, 0], 0] != before[scene.body_indices[0, 0], 0]
    for actual, saved in zip(observations, original, strict=True):
        np.testing.assert_array_equal(actual["thread_positions"], saved["thread_positions"])
        assert actual["thread_diagnostics"] == saved["thread_diagnostics"]
    observations[0]["rigid_body_poses"][1, 0] += 0.001
    with pytest.raises(ValueError, match="disagrees"):
        scene.update(state, observations, positions, poses)


def test_display_offsets_apply_to_tissue_and_thread_once_without_changing_snapshots():
    geometry, observations = _fixture()
    builder = newton.ModelBuilder()
    scene = PhysicalSurgicalRenderScene(builder, geometry, 2, "cpu")
    state = builder.finalize(device="cpu").state()
    positions = np.array([item["tissue_positions"] for item in observations])
    poses = np.array([item["needle_pose"] for item in observations])
    scene.update(state, observations, positions, poses)
    local = state.particle_q.numpy().copy()
    offsets = np.zeros_like(local)
    offsets[len(local) // 2 :, 0] = 0.45
    for _ in range(2):
        scene.update(state, observations, positions, poses, particle_offsets=offsets)
        np.testing.assert_array_equal(state.particle_q.numpy(), local + offsets)
    np.testing.assert_array_equal(positions, [item["tissue_positions"] for item in observations])


def test_physical_render_uses_the_exported_shaft_length():
    geometry, _observations = _fixture()
    geometry["rigid_body_labels"] += ["jaw1", "jaw2"]
    geometry["grippers"] = [
        {
            "instrument": "PSM1",
            "palm_body_index": 0,
            "jaw_body_indices": [2, 3],
            "parameters": {"shaft_length_m": 0.12},
        }
    ]
    builder = newton.ModelBuilder()
    scene = PhysicalSurgicalRenderScene(builder, geometry, 2, "cpu")
    shaft = scene.assets[0].meshes[0]
    assert scene.assets[0].metadata["shaft_centerline_length_m"] == 0.12
    # This also bounds initial viewer framing, which consumes these same meshes.
    assert -0.14 < shaft.vertices[:, 1].min() < -0.13
    model = builder.finalize(device="cpu")
    assert model.body_count == 8


def test_metal_reflection_depends_on_view_and_preserves_nonmetal_samples():
    shape = (2, 2, 4)
    hdr = wp.array(np.full((*shape, 3), 0.25, np.float32), dtype=wp.vec3, device="cpu")
    normals = wp.array(np.broadcast_to([0.0, 0.0, 1.0], (*shape, 3)).copy(), dtype=wp.vec3, device="cpu")
    shapes = np.zeros(shape, np.uint32)
    shapes[:, :, 2:] = 1  # Nonmetal control pixels.
    ids = wp.array(shapes, dtype=wp.uint32, device="cpu")
    depths = wp.array(np.ones(shape, np.float32), dtype=float, device="cpu")
    rays = np.zeros((2, 4, 1, 2, 3), np.float32)
    rays[:, :, 0, 1, 2] = -1
    cameras = wp.array(
        [wp.transform_identity(), wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.7))],
        dtype=wp.transform,
        device="cpu",
    )
    colors = wp.empty((2, 1, 2), dtype=wp.uint32, device="cpu")
    depth = wp.empty((2, 1, 2), dtype=float, device="cpu")
    wp.launch(
        resolve_metal_samples,
        (2, 1, 2),
        [
            hdr,
            normals,
            ids,
            depths,
            wp.array(rays, dtype=wp.vec3, device="cpu"),
            cameras,
            wp.array([0.19, -1.0], dtype=float, device="cpu"),
            colors,
            depth,
        ],
        device="cpu",
    )
    pixels = colors.numpy()
    assert pixels[0, 0, 0] != pixels[1, 0, 0]
    assert pixels[0, 0, 1] == pixels[1, 0, 1]
    np.testing.assert_array_equal(depth.numpy(), np.ones((2, 1, 2)))


@pytest.mark.integration
def test_live_physical_stereo_is_idempotent_and_worlds_are_isolated():
    geometry, observations = _fixture()
    renderer = StereoRenderer(geometry, 2, width=64, height=48, device="cpu")
    before = renderer.render(observations)
    np.testing.assert_array_equal(before, renderer.render(observations))
    np.testing.assert_array_equal(before[0], before[1])
    assert renderer.appearance_metadata() == {"mode": "surgical", "version": 2}
    observations[0]["needle_pose"][0] += 0.008
    observations[0]["rigid_body_poses"][1] = observations[0]["needle_pose"]
    after = renderer.render(observations)
    assert np.count_nonzero(after[0] != before[0]) > 20
    np.testing.assert_array_equal(after[1], before[1])
