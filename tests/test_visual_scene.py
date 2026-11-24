"""Native phantom alignment, retained CAD frames and truthful visual materials."""

import json
from pathlib import Path

import numpy as np
import pytest

from isaaclab_suturebot.data import default_recording_path
from isaaclab_suturebot.visual_scene import _mesh, load_dvrk_tool, load_native_phantom


def test_full_phantom_surface_matches_native_fem_geometry_without_cut_faces():
    from newton_solver_suturebot import load_mesh_regions

    asset = load_native_phantom()
    recording = default_recording_path()
    root = (recording.parent / "../../..").resolve()
    native = root / "phantom_pad/phantom_regions.usd"
    mapping = json.loads(native.with_name("suturebot_region_map.json").read_text())["regions"]
    source_ids = {item["id"]: item["source_region_id"] for item in mapping}
    assert len(asset.meshes) == 12
    for mesh in asset.meshes:
        expected = load_mesh_regions(native, [source_ids[int(mesh.name.removeprefix("Region"))]])
        np.testing.assert_allclose(mesh.vertices, expected.vertices, atol=1e-8, rtol=0)
        # Compare triangle vertex sets independently of source ordering/winding.
        actual_faces = {tuple(row) for row in np.sort(mesh.triangles, axis=1)}
        expected_faces = {tuple(row) for row in np.sort(expected.exterior_surface_triangles, axis=1)}
        assert actual_faces == expected_faces
        assert mesh.uvs is None and mesh.texture_path is None
        np.testing.assert_allclose(mesh.diffuse_rgb, [0.86, 0.48, 0.40], atol=2e-8)
    assert "no photographic" in asset.metadata["appearance"]


@pytest.mark.parametrize(
    "instrument,filename", [("PSM1", "large_needle_driver.usdc"), ("PSM2", "debakey_forceps.usdc")]
)
def test_tool_assembly_preserves_original_mesh_dimensions_and_component_frames(instrument, filename):
    from pxr import Usd

    asset = load_dvrk_tool(instrument=instrument)
    root = (default_recording_path().parent / "../../..").resolve()
    source = Usd.Stage.Open(str(root / "dvrk/models/tools" / filename))
    assert [mesh.name for mesh in asset.meshes] == ["roll", "pitch", "yaw", "jaw1", "jaw2"]
    for mesh in asset.meshes:
        original = np.asarray(source.GetPrimAtPath(f"/Tool/{mesh.name}/CAD").GetAttribute("points").Get())
        transform = asset.component_transforms[mesh.name]
        expected = original @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(mesh.vertices, expected, atol=4e-8, rtol=0)
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12)
        assert not any(word in mesh.source_prim for word in ("Camera", "Fixture", "Table"))
    np.testing.assert_allclose(asset.component_transforms["yaw"], np.eye(4), atol=1e-12)
    assert np.ptp(asset.meshes[0].vertices[:, 1]) > 0.55
    assert all(mesh.metallic == 1 for mesh in asset.meshes[1:])
    assert "no articulation" in asset.metadata["physics"]


@pytest.mark.parametrize("instrument", ["PSM1", "PSM2"])
def test_shortened_shaft_preserves_distal_detail_diameter_jaws_and_source_asset(instrument):
    original = load_dvrk_tool(instrument=instrument)
    shortened = load_dvrk_tool(instrument=instrument, shaft_length_m=0.12)
    source, short = original.meshes[0], shortened.meshes[0]
    proximal = source.vertices[:, 1] < -0.02
    assert proximal.any() and (~proximal).any()
    np.testing.assert_allclose(short.vertices[proximal, 1], source.vertices[proximal, 1] + 0.427, atol=3e-8)
    np.testing.assert_array_equal(short.vertices[:, [0, 2]], source.vertices[:, [0, 2]])
    np.testing.assert_array_equal(short.vertices[~proximal], source.vertices[~proximal])
    np.testing.assert_array_equal(short.triangles, source.triangles)
    for before, after in zip(original.meshes[1:], shortened.meshes[1:], strict=True):
        np.testing.assert_array_equal(after.vertices, before.vertices)
        np.testing.assert_array_equal(after.triangles, before.triangles)
    # Visual and collision rear ends move by exactly the same amount.
    capsule_rear_before, capsule_rear_after = -0.0121 - 0.547, -0.0121 - 0.12
    assert short.vertices[:, 1].min() - capsule_rear_after == pytest.approx(
        source.vertices[:, 1].min() - capsule_rear_before, abs=3e-8
    )
    assert shortened.metadata["shaft_centerline_length_m"] == 0.12
    np.testing.assert_array_equal(load_dvrk_tool(instrument=instrument).meshes[0].vertices, source.vertices)


@pytest.mark.parametrize("length", [0, -0.1, np.nan, np.inf, 0.548])
def test_invalid_shaft_length_is_rejected(length):
    with pytest.raises(ValueError, match="Shaft centreline"):
        load_dvrk_tool(shaft_length_m=length)


def test_jaw_opening_rotates_original_jaws_symmetrically_about_source_pin():
    closed = load_dvrk_tool()
    opened = load_dvrk_tool(jaw_opening=0.2)
    for name in ("roll", "pitch", "yaw"):
        np.testing.assert_array_equal(opened.component_transforms[name], closed.component_transforms[name])
    bite = np.array([0.0, 0.006, 0.0, 1.0])
    left = opened.component_transforms["jaw1"] @ bite
    right = opened.component_transforms["jaw2"] @ bite
    assert left[0] < 0 < right[0]
    np.testing.assert_allclose(left[1:], right[1:], atol=1e-12)
    assert np.linalg.norm(left[:3] - right[:3]) == pytest.approx(2 * 0.006 * np.sin(0.1))
    for invalid in (-1, np.nan, np.inf, 2):
        with pytest.raises(ValueError):
            load_dvrk_tool(jaw_opening=invalid)


def test_face_varying_uv_seams_keep_original_vertex_binding(tmp_path):
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
    values = np.array([[0, 0], [1, 0], [1, 1], [0.2, 0.2], [0.8, 0.8], [0, 1]], np.float32)
    uv.Set(values.tolist())
    actual = _mesh(mesh.GetPrim(), np.eye(4), name="test", frame="native", asset_root=Path(tmp_path))
    np.testing.assert_array_equal(actual.source_vertex_indices, [0, 1, 2, 0, 2, 3])
    np.testing.assert_array_equal(actual.uvs, values)
    np.testing.assert_array_equal(actual.triangles, [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(actual.vertices[0], actual.vertices[3])
    assert not np.array_equal(actual.uvs[0], actual.uvs[3])
