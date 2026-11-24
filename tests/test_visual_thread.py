"""Actual CPU thread dynamics, clock/reset semantics and world isolation."""

import copy

import numpy as np
import pytest

from isaaclab_suturebot.visual_thread import VisualThread


def scene(count=2):
    top = np.array([[-0.08, -0.06, 0], [0.08, -0.06, 0], [0.08, 0.06, 0], [-0.08, 0.06, 0]])
    reference = np.vstack((top, top - [0, 0, 0.005]))
    triangles = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ]
    )
    geometry = {
        "tissue_rest_positions": top,
        "reference_positions": reference,
        "reference_triangles": triangles,
        "needle_centerline": np.array([[0, 0, 0], [0.005, 0, 0.003], [0.008, 0, 0.003]]),
    }
    observations = [
        {
            "needle_pose": np.array([0, 0, 0.004, 0, 0, 0, 1.0]),
            "tissue_positions": top.copy(),
            "reset_count": 0,
            "diagnostics": {"physical_time_s": 0.0},
        }
        for _ in range(count)
    ]
    return geometry, observations


def advance(observation, time, *, shift=None):
    observation["diagnostics"]["physical_time_s"] = time
    if shift is not None:
        observation["needle_pose"][:3] += shift


def test_eight_real_worlds_have_fixed_shape_pinned_heads_and_no_input_mutation():
    geometry, observations = scene(8)
    before = copy.deepcopy(observations)
    visual = VisualThread(geometry, 8, "cpu")
    initial = visual.update(observations)
    assert initial.shape == (8, 181, 3)
    assert initial.dtype == np.float32
    assert len({world.solver.q.ptr for world in visual.worlds}) == 8
    for index in range(8):
        np.testing.assert_array_equal(initial[0], initial[index])
    for item in observations:
        advance(item, 1 / 60)
    advance(observations[0], 1 / 60, shift=np.array([0.0002, 0, 0]))
    actual = visual.update(observations)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual[0, 0], [0.0082, 0, 0.007], atol=1e-8)
    assert np.max(np.abs(actual[0] - actual[1])) > 1e-5
    for index in range(2, 8):
        np.testing.assert_array_equal(actual[1], actual[index])
    for index, item in enumerate(observations):
        np.testing.assert_array_equal(item["tissue_positions"], before[index]["tissue_positions"])
    assert [item["visual_substeps"] for item in visual.diagnostics()] == [4] * 8


def test_repeated_render_and_selective_reset_preserve_other_world_history():
    geometry, observations = scene()
    visual = VisualThread(geometry, 2, "cpu")
    initial = visual.update(observations)
    advance(observations[0], 1 / 60)
    stepped = visual.update(observations)
    assert np.max(np.abs(stepped[0] - initial[0])) > 1e-7  # real gravity, stationary needle
    np.testing.assert_array_equal(stepped[1], initial[1])
    states = [[array.numpy().copy() for array in world.solver.state] for world in visual.worlds]
    np.testing.assert_array_equal(visual.update(observations), stepped)
    for world, saved in zip(visual.worlds, states, strict=True):
        for array, value in zip(world.solver.state, saved, strict=True):
            np.testing.assert_array_equal(array.numpy(), value)
    observations[1]["reset_count"] = 1
    reset = visual.update(observations)
    np.testing.assert_array_equal(reset[0], stepped[0])
    np.testing.assert_array_equal(reset[1], initial[1])
    assert visual.diagnostics()[0]["visual_substeps"] == 4
    assert visual.diagnostics()[1]["visual_substeps"] == 0
    # Resetting the moved world clears velocities and every contact anchor.
    observations[0]["reset_count"] = 2
    advance(observations[0], 0)
    np.testing.assert_array_equal(visual.update(observations)[0], initial[0])
    assert not np.any(visual.worlds[0].solver.qd.numpy())


def test_full_pad_contacts_follow_only_accepted_active_vertices_and_react_privately():
    geometry, observations = scene(1)
    visual = VisualThread(geometry, 1, "cpu")
    visual.update(observations)
    for index in range(1, 5):
        advance(observations[0], index / 60)
        visual.update(observations)
    assert visual.diagnostics()[0]["maximum_contact_force_N"] > 0
    observations[0]["tissue_positions"][:, 2] += 0.0002
    advance(observations[0], 5 / 60)
    visual.update(observations)
    world = visual.worlds[0]
    np.testing.assert_allclose(world.contact._points.numpy()[:4], observations[0]["tissue_positions"], atol=1e-8)
    np.testing.assert_array_equal(
        world.contact._points.numpy()[4:], geometry["reference_positions"][4:].astype(np.float32)
    )
    assert world.solver.max_eyelets == 0
    assert world.contact.track_count == 0
    assert np.isfinite(world.discarded_force.numpy()).all()
    assert visual.metadata()["tissue_force_feedback"] is False
    assert visual.metadata()["needle_force_feedback"] is False
    assert visual.metadata()["puncture_track_constraints"] is False


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_invalid_time_fails_before_advancing_any_world(value):
    geometry, observations = scene()
    visual = VisualThread(geometry, 2, "cpu")
    visual.update(observations)
    advance(observations[0], 1 / 60)
    advance(observations[1], value)
    with pytest.raises(ValueError, match="physical_time"):
        visual.update(observations)
    assert all(item["visual_substeps"] == 0 for item in visual.diagnostics())


def test_changed_same_time_and_large_skips_require_explicit_clock_or_reset():
    geometry, observations = scene(1)
    visual = VisualThread(geometry, 1, "cpu")
    visual.update(observations)
    observations[0]["needle_pose"][0] += 0.001
    with pytest.raises(ValueError, match="without advancing"):
        visual.update(observations)
    advance(observations[0], 1.0)
    with pytest.raises(ValueError, match="skipped"):
        visual.update(observations)
    observations[0]["reset_count"] += 1
    assert np.isfinite(visual.update(observations)).all()
    assert visual.diagnostics()[0]["visual_substeps"] == 0


def test_privileged_action_target_and_progress_fields_cannot_drive_thread():
    geometry, observations = scene(1)
    visual = VisualThread(geometry, 1, "cpu")
    initial = visual.update(observations)
    observations[0].update(target_pose=np.full(7, 1e6), action=np.full(6, np.nan), stage="extract", success=True)
    np.testing.assert_array_equal(visual.update(observations), initial)


def test_invalid_reference_mapping_is_rejected_before_solving():
    geometry, _ = scene(1)
    geometry["tissue_rest_positions"][0, 0] += 0.001
    with pytest.raises(ValueError, match="match the full pad"):
        VisualThread(geometry, 1, "cpu")


def test_explicit_mapping_preserves_vertex_identity_with_duplicate_coordinates():
    geometry, _ = scene(1)
    geometry["reference_positions"] = np.vstack((geometry["reference_positions"], geometry["reference_positions"][:1]))
    geometry["active_reference_indices"] = np.array([8, 1, 2, 3])
    visual = VisualThread(geometry, 1, "cpu")
    np.testing.assert_array_equal(visual.active_ids, [8, 1, 2, 3])
    del geometry["active_reference_indices"]
    with pytest.raises(ValueError, match="Duplicate"):
        VisualThread(geometry, 1, "cpu")


@pytest.mark.parametrize("mapping", [[0, 1, 2], [0, 1, 2, 9], [0, 1, 2, 2], [0.0, 1, 2, 3], [0, 1, 2, 4]])
def test_explicit_mapping_rejects_invalid_indices_and_mismatched_geometry(mapping):
    geometry, _ = scene(1)
    geometry["active_reference_indices"] = np.asarray(mapping)
    with pytest.raises(ValueError, match="active-reference mapping"):
        VisualThread(geometry, 1, "cpu")
