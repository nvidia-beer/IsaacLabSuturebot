"""Actual link-local CAD binding for both Newton inspection render models."""

from dataclasses import replace

import newton
import numpy as np
import pytest
import warp as wp

from isaaclab_suturebot.physical_surgical_render import PhysicalSurgicalRenderScene
from isaaclab_suturebot.visual_scene import load_dvrk_tool, physical_tool_parts


def _assembly():
    return {
        "instrument": "PSM1",
        "palm_body_index": 3,
        "jaw_body_indices": [4, 5],
        "parameters": {"shaft_length_m": 0.12},
        "part_body_indices": {"roll": 1, "pitch": 2, "yaw": 3, "jaw1": 4, "jaw2": 5},
    }


def _geometry(asset):
    assembly = _assembly()
    poses = np.zeros((6, 7), dtype=np.float32)
    poses[:, 6] = 1
    poses[0, :3] = [0.01, 0, 0.03]
    for name, body in assembly["part_body_indices"].items():
        transform = asset.component_transforms[name]
        poses[body, :3] = transform[:3, 3]
        poses[body, 3:] = np.asarray(wp.quat_from_matrix(wp.mat33(transform[:3, :3])))
    tissue = np.array([[-0.02, -0.02, -0.01], [0.02, -0.02, -0.01], [0, 0.02, -0.01]])
    return {
        "control_mode": "physical_grasp",
        "rigid_body_labels": ["needle", "roll", "pitch", "yaw", "jaw1", "jaw2"],
        "rigid_body_rest_poses": poses,
        "needle_body_index": 0,
        "grippers": [assembly],
        "tissue_rest_positions": tissue,
        "tissue_triangles": np.array([[0, 1, 2]]),
        "thread_radius": 0.00015,
        "thread_point_count": 3,
    }


def test_component_local_frames_round_trip_shortened_cad_and_rotate_normals():
    source = load_dvrk_tool(shaft_length_m=0.12)
    normals = np.broadcast_to([1.0, 0.0, 0.0], source.meshes[0].vertices.shape).copy()
    asset = replace(source, meshes=(replace(source.meshes[0], normals=normals), *source.meshes[1:]))
    parts = physical_tool_parts(asset, _assembly(), body_count=6)
    assert [body for body, _ in parts] == [1, 2, 3, 4, 5]
    for (_, local), assembled in zip(parts, asset.meshes, strict=True):
        transform = asset.component_transforms[local.name]
        reconstructed = local.vertices @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(reconstructed, assembled.vertices, atol=2e-8, rtol=0)
        np.testing.assert_array_equal(local.triangles, assembled.triangles)
        assert local.metallic == assembled.metallic and local.roughness == assembled.roughness
        assert local.coordinate_frame == f"PSM1 {local.name} body"
        if local.normals is not None:
            np.testing.assert_allclose(local.normals @ transform[:3, :3].T, assembled.normals, atol=1e-7)
    # Frame conversion neither extends the shaft again nor modifies source data.
    np.testing.assert_array_equal(asset.meshes[0].vertices, source.meshes[0].vertices)
    assert source.meshes[0].vertices[:, 1].min() > -0.14


def test_legacy_layout_keeps_palm_local_meshes_and_independent_jaws():
    asset, assembly = load_dvrk_tool(shaft_length_m=0.12), _assembly()
    del assembly["part_body_indices"]
    parts = physical_tool_parts(asset, assembly, body_count=6)
    assert [body for body, _ in parts] == [3, 3, 3, 4, 5]
    assert all(local is original for (_, local), original in zip(parts, asset.meshes, strict=True))


@pytest.mark.parametrize("change", ["missing", "absent", "invalid_frame"])
def test_invalid_articulated_mapping_fails_instead_of_attaching_parts_to_palm(change):
    asset, assembly = load_dvrk_tool(), _assembly()
    if change == "missing":
        del assembly["part_body_indices"]["pitch"]
    elif change == "absent":
        assembly["part_body_indices"]["pitch"] = 6
    else:
        transforms = dict(asset.component_transforms)
        transforms["pitch"] = np.diag([2, 1, 1, 1])
        asset = replace(asset, component_transforms=transforms)
    with pytest.raises(ValueError):
        physical_tool_parts(asset, assembly, body_count=6)


def test_both_render_builders_attach_component_local_cad_to_actual_link_bodies():
    from isaaclab_suturebot.physics import populate_worker_worlds

    asset = load_dvrk_tool(shaft_length_m=0.12)
    geometry = _geometry(asset)
    expected = physical_tool_parts(asset, geometry["grippers"][0], body_count=6)
    for stereo in (False, True):
        builder = newton.ModelBuilder()
        if stereo:
            scene = PhysicalSurgicalRenderScene(builder, geometry, 2, "cpu")
            assert [body for body, _ in scene.tool_parts[0]] == [1, 2, 3, 4, 5]
        else:
            populate_worker_worlds(builder, geometry, 2, control_mode="physical_grasp")
        for world in range(2):
            for local_body, mesh in expected:
                body = world * 6 + local_body
                shapes = [index for index, attached in enumerate(builder.shape_body) if attached == body]
                assert len(shapes) == 1
                np.testing.assert_array_equal(builder.shape_source[shapes[0]].vertices, mesh.vertices)
        # The shaft is attached to roll; moving only yaw cannot drag its CAD.
        assert builder.shape_body.count(1) == builder.shape_body.count(3) == 1


def test_trocar_marker_stays_fixed_and_has_no_collision_or_articulation():
    asset = load_dvrk_tool(shaft_length_m=0.12)
    geometry = _geometry(asset)
    pose = np.array([0.03, -0.04, 0.08, 0, 0, 0, 1], dtype=float)
    geometry["grippers"][0]["trocar_pose"] = pose
    builder = newton.ModelBuilder()
    scene = PhysicalSurgicalRenderScene(builder, geometry, 1, "cpu")
    marker = builder.shape_label.index("trocar_marker_0_0")
    assert builder.shape_body[marker] == -1
    np.testing.assert_array_equal(np.asarray(builder.shape_transform[marker]), pose.astype(np.float32))
    assert builder.body_count == 6  # No extra physical/mirror body at the trocar.
    assert not builder.shape_flags[marker] & int(newton.ShapeFlags.COLLIDE_SHAPES)
    assert not builder.shape_flags[marker] & int(newton.ShapeFlags.COLLIDE_PARTICLES)
    mesh = builder.shape_source[marker]
    radii = np.linalg.norm(mesh.vertices[:, :2], axis=1)
    assert radii.min() == pytest.approx(0.0055)
    assert radii.max() == pytest.approx(0.0075)
    np.testing.assert_array_equal(scene.trocar_poses[0], pose)
    assert scene.metadata()["trocar_marker_count"] == 1
