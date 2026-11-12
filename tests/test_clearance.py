"""The online extraction certificate includes inactive pad, capsule, and deformation."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from isaaclab_suturebot.clearance import ExtractionClearance, sample_shaft, shaft_clearance
from isaaclab_suturebot.curriculum import TaskProgress


def box_geometry():
    rest = 0.001 * np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return {
        "tissue_rest_positions": rest,
        "reference_positions": rest.copy(),
        "reference_triangles": faces,
        "needle_centerline": np.array([[0, 0, 0], [-0.006, 0, 0]], dtype=float),
        "needle_radius": 0.00028,
    }


GOAL = np.array([0.003, 0.003, 0, 0, 0, 0, 1], dtype=float)


def test_clear_endpoint_certifies_entire_continuous_capsule_chain():
    geometry = box_geometry()
    proof = ExtractionClearance(geometry, GOAL)
    assert abs(proof.endpoint_winding) < 1e-10
    assert proof.endpoint_clearance > 0
    assert proof.lower_bound(GOAL, geometry["tissue_rest_positions"]) == proof.endpoint_clearance
    # The centerline sits 2 mm above the box. The bound includes capsule radius,
    # the unsampled-segment gap, and the numeric margin.
    assert proof.endpoint_clearance <= 0.002 - geometry["needle_radius"] - proof.maximum_gap / 2


def test_outside_tip_empty_track_cannot_hide_intersecting_trailing_shaft():
    geometry = box_geometry()
    geometry.update(
        ready_pose=GOAL.copy(),
        needle_span=1.0,
        insertion_plan={
            "center": np.array([0, 0.003, 0]),
            "radial": np.array([1, 0, 0]),
            "tangent": np.array([0, 1, 0]),
            "axis": np.array([0, 0, 1]),
            "local_basis": np.eye(3),
            "arc_center_local": np.array([-0.003, 0, 0]),
            "radius": 0.003,
            "finish_angle": -1.0,
        },
    )
    pose = GOAL.copy()
    pose[1] = 0  # Tip x=3 mm is outside; its 6 mm trailing segment crosses the cube.
    samples, gap = sample_shaft(geometry["needle_centerline"], 0.00014)
    _, actual_clearance, winding = shaft_clearance(
        samples + pose[:3],
        geometry["reference_positions"][geometry["reference_triangles"]],
        geometry["needle_radius"],
        gap,
    )
    assert abs(winding) < 0.5 and actual_clearance < 0
    obs = {
        "needle_pose": pose,
        "needle_velocity": np.zeros(6),
        "tip_position": pose[:3],
        "entry_position": np.zeros(3),
        "exit_position": np.zeros(3),
        "target_pose": pose.copy(),
        "tissue_positions": geometry["tissue_rest_positions"].copy(),
        "tissue_velocities": np.zeros((8, 3)),
        "diagnostics": {
            "status": "outside",
            "engaged_track_length_m": 0,
            "failure_reason": None,
            "interaction_events": [
                {"kind": "entry", "time_s": 1, "entry_error_m": 0, "exit_error_m": 0},
                {"kind": "exit", "time_s": 2, "entry_error_m": 0, "exit_error_m": 0},
            ],
        },
    }
    task = TaskProgress(1, "extract", geometry)
    _, done, metrics = task.update([obs], np.zeros((1, 6)))
    assert metrics["valid_entry"][0] and metrics["valid_exit"][0]
    assert not done[0] and not metrics["success"][0]
    assert metrics["extraction_clearance_lower_bound_m"][0] < 0
    obs["needle_pose"] = GOAL.copy()
    _, done, metrics = task.update([obs], np.zeros((1, 6)))
    assert done[0] and metrics["success"][0]


def test_translation_rotation_and_node_deformation_all_reduce_bound():
    geometry = box_geometry()
    proof = ExtractionClearance(geometry, GOAL)
    pose = GOAL.copy()
    pose[0] += 0.0002
    angle = 0.12
    pose[3:] = [0, 0, np.sin(angle / 2), np.cos(angle / 2)]
    moved = geometry["tissue_rest_positions"].copy()
    moved[0, 0] += 0.0003
    expected = proof.endpoint_clearance - 0.0002 - 2 * 0.006 * np.sin(angle / 2) - 0.0003
    assert proof.lower_bound(pose, moved) == pytest.approx(expected, abs=1e-15)
    pose[3:] *= -1
    assert proof.lower_bound(pose, moved) == pytest.approx(expected, abs=1e-15)


def test_accepted_quaternion_norm_error_cannot_hide_raw_warp_capsule_contact():
    geometry = box_geometry()
    geometry["needle_centerline"] = np.array([[0.006, 0, 0], [0.0060001, 0, 0]])
    goal = np.array([0.00128007, -0.006, 0, 0, 0, np.sqrt(0.5), np.sqrt(0.5)])
    proof = ExtractionClearance(geometry, goal)
    assert proof.endpoint_clearance > 0
    current = goal.copy()
    current[3:] *= 1 - 9e-6  # Accepted near-unit tolerance, but larger than the 1 nm distance margin.
    # Warp native/quat.h uses this raw quadratic formula, not an implicit
    # normalization. The exact norm-error allowance must cover its displacement.
    q, samples = current[3:], geometry["needle_centerline"]
    points = current[:3] + samples * (2 * q[3] ** 2 - 1) + 2 * q[3] * np.cross(q[:3], samples)
    points += 2 * np.outer(samples @ q[:3], q[:3])
    _, raw_clearance, _ = shaft_clearance(
        points,
        geometry["reference_positions"][geometry["reference_triangles"]],
        geometry["needle_radius"],
        0.0000001,
    )
    assert raw_clearance < 0
    assert proof.lower_bound(current, geometry["tissue_rest_positions"]) < 0


def test_deformation_can_make_clear_reference_endpoint_uncertifiable():
    geometry = box_geometry()
    proof = ExtractionClearance(geometry, GOAL)
    moved = geometry["tissue_rest_positions"].copy()
    moved[:, 1] += 0.003
    assert proof.lower_bound(GOAL, moved) < 0


def test_motion_bound_never_exceeds_direct_deformed_surface_certificate():
    geometry = box_geometry()
    proof = ExtractionClearance(geometry, GOAL)
    samples, gap = sample_shaft(geometry["needle_centerline"], 0.00014)
    rng = np.random.default_rng(173)
    positive = 0
    for _ in range(40):
        pose = GOAL.copy()
        pose[:3] += rng.uniform(-0.001, 0.001, 3)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(-0.15, 0.15)
        pose[3:] = np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)]
        positions = geometry["tissue_rest_positions"] + rng.uniform(-0.0002, 0.0002, (8, 3))
        q = pose[3:]
        points = (
            pose[:3] + samples + 2 * q[3] * np.cross(q[:3], samples) + 2 * np.cross(q[:3], np.cross(q[:3], samples))
        )
        _, direct, winding = shaft_clearance(
            points, positions[geometry["reference_triangles"]], geometry["needle_radius"], gap
        )
        bound = proof.lower_bound(pose, positions)
        assert bound <= direct + 1e-12
        if bound > 0:
            positive += 1
            assert direct > 0 and abs(winding) < 0.5
    assert 0 < positive < 40, "Exercise both certified and inconclusive live states"


def test_reference_enclosed_in_inactive_tissue_is_rejected_despite_unsigned_gap():
    geometry = box_geometry()
    # No active tissue is near the goal; a second, closed inactive component is.
    large_box = geometry["reference_positions"] * 10 + GOAL[:3]
    geometry["reference_positions"] = np.vstack((geometry["reference_positions"], large_box))
    geometry["reference_triangles"] = np.vstack((geometry["reference_triangles"], geometry["reference_triangles"] + 8))
    with pytest.raises(ValueError, match="outside"):
        ExtractionClearance(geometry, GOAL)


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "open",
        "orientation",
        "mapping",
        "duplicate",
        "nan",
        "radius",
        "gap",
        "segment",
        "quaternion",
        "contact",
    ],
)
def test_invalid_geometry_or_unclear_endpoint_cannot_create_certificate(issue):
    geometry = box_geometry()
    goal = GOAL.copy()
    spacing = 0.00014
    if issue == "missing":
        del geometry["reference_positions"]
    elif issue == "open":
        geometry["reference_triangles"] = geometry["reference_triangles"][:-1]
    elif issue == "orientation":
        geometry["reference_triangles"][0] = geometry["reference_triangles"][0, ::-1]
    elif issue == "mapping":
        geometry["tissue_rest_positions"][0, 0] += 1e-9
    elif issue == "duplicate":
        geometry["tissue_rest_positions"][0] = geometry["tissue_rest_positions"][1]
    elif issue == "nan":
        geometry["needle_centerline"][0, 0] = np.nan
    elif issue == "radius":
        geometry["needle_radius"] = -0.001
    elif issue == "gap":
        spacing = 0
    elif issue == "segment":
        geometry["needle_centerline"][1] = geometry["needle_centerline"][0]
    elif issue == "quaternion":
        goal[3:] = 0
    else:
        goal[1] = 0.0011  # Centerline outside, capsule touching tissue.
    with pytest.raises(ValueError):
        ExtractionClearance(geometry, goal, spacing=spacing)


@pytest.mark.parametrize("issue", ["shape", "nan", "quaternion"])
def test_invalid_live_state_is_rejected(issue):
    geometry = box_geometry()
    proof = ExtractionClearance(geometry, GOAL)
    pose, positions = GOAL.copy(), geometry["tissue_rest_positions"].copy()
    if issue == "shape":
        positions = positions[:-1]
    elif issue == "nan":
        positions[0, 0] = np.nan
    else:
        pose[3:] = 0
    with pytest.raises(ValueError):
        proof.lower_bound(pose, positions)


def test_constructor_copies_the_reference_geometry_and_pose():
    geometry = box_geometry()
    rest, goal = geometry["tissue_rest_positions"].copy(), GOAL.copy()
    proof = ExtractionClearance(geometry, goal)
    geometry["tissue_rest_positions"] += 100
    goal += 100
    assert proof.lower_bound(GOAL, rest) == proof.endpoint_clearance


def test_task_rejects_partial_geometry_instead_of_falling_back_to_status():
    with pytest.raises(ValueError, match="extraction plan"):
        TaskProgress(1, "extract", copy.deepcopy(box_geometry()))
