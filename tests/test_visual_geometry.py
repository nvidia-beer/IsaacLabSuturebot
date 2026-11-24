"""Full-pad deformation bindings preserve exterior topology and static context."""

import copy

import numpy as np
import pytest

from isaaclab_suturebot.visual_geometry import FullSurfaceGeometry


def _geometry():
    reference = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.3, 0.3, -0.5],
            [0.7, 0.7, -0.2],
        ]
    )
    active_indices = np.array([5, 2, 0])
    return {
        "reference_positions": reference,
        "reference_triangles": np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]]),
        "active_reference_indices": active_indices,
        "tissue_rest_positions": reference[active_indices],
        "tissue_triangles": np.array([[0, 1, 2]]),
    }


def test_compacts_one_full_surface_and_updates_only_bound_exterior_vertices():
    geometry = _geometry()
    surface = FullSurfaceGeometry(geometry)
    assert len(surface.rest_positions) == 5  # Both interior reference nodes removed.
    np.testing.assert_array_equal(surface.triangles, geometry["reference_triangles"])
    np.testing.assert_array_equal(surface.active_particle_indices, [1, 2])
    np.testing.assert_array_equal(surface.active_surface_indices, [2, 0])
    particles = np.repeat(geometry["tissue_rest_positions"][None], 2, axis=0)
    particles[0] += [0.123, -0.2, 0.5]
    original = particles.copy()
    output = surface.update(particles)
    np.testing.assert_array_equal(output[0, [2, 0]], particles[0, [1, 2]])
    np.testing.assert_array_equal(output[0, [1, 3, 4]], geometry["reference_positions"][[1, 3, 4]])
    np.testing.assert_array_equal(output[1], surface.rest_positions)
    np.testing.assert_array_equal(particles, original)
    output[0] = -100
    np.testing.assert_array_equal(surface.update(particles)[1], surface.rest_positions)
    geometry["reference_positions"][:] = -200
    assert np.all(surface.rest_positions >= 0)
    with pytest.raises(ValueError, match="read-only"):
        surface.rest_positions[0] = 1


def test_explicit_map_allows_only_coordinate_precision_roundoff_and_preserves_updates():
    geometry = _geometry()
    geometry["reference_positions"] += [0.123456789012345, 0.092345678901234, 0.012345678901234]
    geometry["tissue_rest_positions"] = geometry["reference_positions"][geometry["active_reference_indices"]].astype(
        np.float32
    )
    surface = FullSurfaceGeometry(geometry)
    particles = geometry["tissue_rest_positions"][None].copy()
    particles[0, 1, 2] = 0.1234567
    output = surface.update(particles)
    np.testing.assert_array_equal(output[0, [1, 3, 4]], geometry["reference_positions"][[1, 3, 4]])
    np.testing.assert_array_equal(output[0, [2, 0]], particles[0, [1, 2]])
    assert output.dtype == np.float64
    geometry["tissue_rest_positions"][1, 0] += 0.001
    with pytest.raises(ValueError, match="rest geometry"):
        FullSurfaceGeometry(geometry)


def test_legacy_binding_requires_exact_unique_matches_and_rejects_guesses():
    geometry = _geometry()
    expected = FullSurfaceGeometry(geometry)
    del geometry["active_reference_indices"]
    legacy = FullSurfaceGeometry(geometry)
    np.testing.assert_array_equal(legacy.active_surface_indices, expected.active_surface_indices)
    assert "legacy exact" in legacy.mapping_provenance
    missing = copy.deepcopy(geometry)
    missing["tissue_rest_positions"][0, 0] += 1e-12
    with pytest.raises(ValueError, match="exact reference"):
        FullSurfaceGeometry(missing)
    ambiguous = copy.deepcopy(geometry)
    ambiguous["reference_positions"] = np.vstack(
        (ambiguous["reference_positions"], ambiguous["reference_positions"][2])
    )
    with pytest.raises(ValueError, match="Ambiguous legacy"):
        FullSurfaceGeometry(ambiguous)
    ambiguous["active_reference_indices"] = np.array([5, 2, 0])
    FullSurfaceGeometry(ambiguous)  # Explicit source identity resolves coincident points.
    geometry["tissue_rest_positions"][0] = geometry["tissue_rest_positions"][1]
    with pytest.raises(ValueError, match="duplicate active"):
        FullSurfaceGeometry(geometry)


@pytest.mark.parametrize(
    "indices", [[5, 2], [5, 2, 7], [5, 2, -1], [5, 2, 2], [5.0, 2.0, 0.0], [True, False, True], [0, 2, 5]]
)
def test_invalid_or_misordered_explicit_bindings_fail(indices):
    geometry = _geometry()
    geometry["active_reference_indices"] = np.asarray(indices)
    with pytest.raises(ValueError, match="active_reference_indices"):
        FullSurfaceGeometry(geometry)


def test_generic_tissue_scene_compacts_its_surface_without_inventing_context():
    geometry = _geometry()
    generic = {
        "tissue_rest_positions": geometry["reference_positions"],
        "tissue_triangles": geometry["reference_triangles"],
    }
    surface = FullSurfaceGeometry(generic)
    positions = generic["tissue_rest_positions"][None].copy()
    positions[0, 3, 2] = 0.25
    np.testing.assert_array_equal(surface.update(positions)[0], positions[0, :5])
    assert surface.mapping_provenance == "generic tissue surface"
    with pytest.raises(ValueError, match="provided together"):
        FullSurfaceGeometry({**generic, "reference_positions": generic["tissue_rest_positions"]})


def test_bad_topology_nonfinite_updates_and_wrong_batch_shapes_fail():
    for faces in ([[0, 1, 9]], [[0, 0, 1]], [[0, 1, 2], [2, 0, 1]], [[0.0, 1.0, 2.0]]):
        geometry = _geometry()
        geometry["reference_triangles"] = np.asarray(faces)
        with pytest.raises(ValueError):
            FullSurfaceGeometry(geometry)
    surface = FullSurfaceGeometry(_geometry())
    for values in (np.zeros((3, 3)), np.zeros((1, 4, 3)), np.zeros((0, 3, 3)), np.full((1, 3, 3), np.nan)):
        with pytest.raises(ValueError, match="Active positions"):
            surface.update(values)


def test_real_bundled_pad_binding_keeps_all_static_regions_and_active_motion():
    from newton_solver_suturebot import load_mesh_regions

    from isaaclab_suturebot.data import default_recording_path

    asset = (default_recording_path().parent / "../../../phantom_pad/phantom_regions.usd").resolve()
    reference, active = load_mesh_regions(asset), load_mesh_regions(asset, [6])
    mapping = np.searchsorted(reference.global_vertex_indices, active.global_vertex_indices)
    geometry = {
        "reference_positions": reference.vertices,
        "reference_triangles": reference.exterior_surface_triangles,
        "active_reference_indices": mapping,
        "tissue_rest_positions": active.vertices,
        "tissue_triangles": active.exterior_surface_triangles,
    }
    surface = FullSurfaceGeometry(geometry)
    assert len(surface.rest_positions) < len(reference.vertices)
    assert len(surface.triangles) == len(reference.exterior_surface_triangles)
    assert len(surface.triangles) > len(active.exterior_surface_triangles)
    positions = np.stack((active.vertices + [0.0, 0.0, 0.0001], active.vertices))
    result = surface.update(positions)
    np.testing.assert_array_equal(
        result[0, surface.active_surface_indices], positions[0, surface.active_particle_indices]
    )
    static = np.ones(len(surface.rest_positions), dtype=bool)
    static[surface.active_surface_indices] = False
    np.testing.assert_array_equal(result[0, static], surface.rest_positions[static])
    np.testing.assert_array_equal(result[1], surface.rest_positions)
