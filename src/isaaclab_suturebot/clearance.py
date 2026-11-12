"""Conservative full-needle clearance against a closed, deforming tissue pad.

All queries are CPU NumPy operations. The expensive endpoint/surface query is
performed once; online certificates need only pose and active-node displacement.
"""

from __future__ import annotations

import numpy as np
from newton_solver_suturebot.examples._needle_insertion_geometry import _distance_to_triangles


def indexed_cells(data, key, width, vertex_count):
    cells = np.asarray(data[key])
    if cells.ndim != 2 or cells.shape[1] != width or not len(cells) or cells.dtype.kind not in "iu":
        raise ValueError(f"{key} must contain nonempty integer cells of width {width}")
    if cells.min() < 0 or cells.max() >= vertex_count:
        raise ValueError(f"{key} contains an out-of-range vertex")
    return cells


def closed_surface(faces):
    """Winding is meaningful only on a closed, consistently oriented surface."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    if np.any(counts != 2) or np.any(np.bincount(inverse, weights=direction) != 0):
        raise ValueError("Full-pad surface must be closed and consistently oriented")


def sample_shaft(centerline, spacing):
    centerline = point_array(centerline, "Needle centerline")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Sample spacing must be finite and positive")
    lengths = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Needle centerline cannot contain zero-length segments")
    parts = []
    for start, end, length in zip(centerline[:-1], centerline[1:], lengths, strict=True):
        count = max(1, int(np.ceil(length / spacing)))
        parts.append(start + (np.arange(count) / count)[:, None] * (end - start))
    samples = np.concatenate((*parts, centerline[-1:]))
    return samples, float(np.linalg.norm(np.diff(samples, axis=0), axis=1).max())


def shaft_clearance(points, triangles, radius, maximum_gap):
    """Subtract radius and a Lipschitz bound covering every unsampled segment."""
    points = point_array(points, "Sampled shaft")
    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Full-pad triangles must be finite [N, 3, 3], N > 0")
    if not np.isfinite([radius, maximum_gap]).all() or radius <= 0 or maximum_gap < 0:
        raise ValueError("Capsule radius must be positive and maximum sample gap nonnegative")
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    distances = []
    for point in points:
        delta = np.maximum(np.maximum(lower - point, point - upper), 0)
        bound_sq = np.sum(delta * delta, axis=1)
        nearest = int(np.argmin(bound_sq))
        distance_bound = _distance_to_triangles(point, triangles[nearest : nearest + 1])
        candidates = triangles[bound_sq <= (distance_bound + 1e-12) ** 2]
        distances.append(_distance_to_triangles(point, candidates))
    relative = triangles - points[0]
    a, b, c = relative[:, 0], relative[:, 1], relative[:, 2]
    na, nb, nc = (np.linalg.norm(value, axis=1) for value in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (
        na * nb * nc
        + np.einsum("ij,ij->i", a, b) * nc
        + np.einsum("ij,ij->i", b, c) * na
        + np.einsum("ij,ij->i", c, a) * nb
    )
    winding = float(np.sum(2 * np.arctan2(numerator, denominator)) / (4 * np.pi))
    minimum_distance = float(min(distances))
    # A small additional numerical margin makes the bound conservative with
    # respect to the floating-point point/triangle queries used here.
    clearance = minimum_distance - radius - maximum_gap / 2 - 1e-9
    return minimum_distance, clearance, winding


def determinants(positions, tetrahedra):
    corners = positions[tetrahedra]
    return np.linalg.det((corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1))


def point_array(values, name):
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite [N, 3] points, N >= 2")
    return points


def active_reference_indices(rest, reference):
    """Map every simulated node to the full pad; all other nodes stay fixed."""
    lookup = {tuple(point): index for index, point in enumerate(reference)}
    if len(lookup) != len(reference):
        raise ValueError("Duplicate full-pad positions make the active-region mapping ambiguous")
    try:
        active_ids = np.array([lookup[tuple(point)] for point in rest])
    except KeyError as error:
        raise ValueError("Active rest geometry does not match the full pad exactly") from error
    if len(np.unique(active_ids)) != len(active_ids):
        raise ValueError("Active-region mapping must be one-to-one")
    return active_ids


def unit_pose(values):
    pose = np.asarray(values, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Needle pose must contain finite xyz and quaternion xyzw")
    norm = np.linalg.norm(pose[3:])
    if abs(norm - 1) > 1e-5:
        raise ValueError("Needle orientation must be a unit quaternion")
    pose = pose.copy()
    pose[3:] /= norm
    return pose


def quaternion_normalization_bound(quaternion, maximum_local_radius):
    """Bound raw Warp rotation versus unit-quaternion rotation in metres.

    Callers validate the finite near-unit quaternion before using this helper.
    Warp's raw quaternion matrix differs from its normalized rotation by at
    most 2*abs(norm(q)**2 - 1) in operator norm. Even accepted float32 roundoff
    must be accounted for when claiming a strictly positive geometric bound.
    """
    return 2 * maximum_local_radius * abs(float(np.dot(quaternion, quaternion)) - 1)


class ExtractionClearance:
    """Sufficient, deliberately conservative full-shaft outside certificate.

    At the clear reference pose we certify the connected capsule chain against
    every triangle of the closed rest pad, including inactive tissue. For any
    later state, subtract a bound on displacement of every centerline point and
    every surface point. The latter is bounded by maximum active-node motion,
    because triangles use barycentric interpolation and inactive nodes are fixed.
    The source supplies the outward boundary of its welded, positive-volume
    tetrahedral pad and rejects invalid accepted states. Edge closure checks here
    do not validate arbitrary overlapping or self-intersecting triangle soups.

    A positive remainder gives separation throughout a straight interpolation
    of corresponding centerline/surface points from the reference state. Winding
    cannot change without a crossing, so the entire current capsule chain stays
    in the outside component. This proves endpoint clearance, not clearance of
    the actual historical insertion trajectory. Negative bounds are inconclusive.
    """

    def __init__(self, geometry, goal_pose, *, spacing=0.00014):
        try:
            self.rest = point_array(geometry["tissue_rest_positions"], "Active rest tissue").copy()
            reference = point_array(geometry["reference_positions"], "Full rest pad")
            line = point_array(geometry["needle_centerline"], "Needle centerline")
            radius = float(geometry["needle_radius"])
            faces = indexed_cells(geometry, "reference_triangles", 3, len(reference))
        except KeyError as error:
            raise ValueError(f"Missing full-pad extraction geometry: {error.args[0]}") from error
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Needle capsule radius must be finite and positive")
        closed_surface(faces)
        self.active_ids = active_reference_indices(self.rest, reference)
        triangles = reference[faces]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        if np.any(areas <= 0):
            raise ValueError("Degenerate full-pad surface cannot establish winding or clearance")
        self.goal_pose = unit_pose(goal_pose)
        samples, self.maximum_gap = sample_shaft(line, spacing)
        quat = self.goal_pose[3:]
        points = (
            self.goal_pose[:3]
            + samples
            + 2 * quat[3] * np.cross(quat[:3], samples)
            + 2 * np.cross(quat[:3], np.cross(quat[:3], samples))
        )
        self.minimum_sample_distance, self.endpoint_clearance, self.endpoint_winding = shaft_clearance(
            points, triangles, radius, self.maximum_gap
        )
        if not abs(self.endpoint_winding) < 0.5 or not self.endpoint_clearance > 0:
            raise ValueError("Planned extraction endpoint cannot certify the full needle outside the rest pad")
        # Norm is convex along each authored straight centerline segment, so its
        # maximum occurs at an endpoint. Capsule balls need no extra rotation
        # allowance: their isotropic radius is already subtracted above.
        self.maximum_local_radius = float(np.linalg.norm(line, axis=1).max())

    def lower_bound(self, needle_pose, tissue_positions):
        """Return a signed lower bound in metres; positive certifies clearance."""
        pose = unit_pose(needle_pose)
        positions = np.asarray(tissue_positions, dtype=np.float64)
        if positions.shape != self.rest.shape or not np.isfinite(positions).all():
            raise ValueError("Current tissue must match the finite active rest-node array")
        translation = float(np.linalg.norm(pose[:3] - self.goal_pose[:3]))
        # For shortest relative angle theta, d = 2*sin(theta/4) is the
        # quaternion chord length. d*sqrt(4-d*d) = 2*sin(theta/2), evaluated
        # without cancellation near the reference orientation; q and -q agree.
        chord = min(np.linalg.norm(pose[3:] - self.goal_pose[3:]), np.linalg.norm(pose[3:] + self.goal_pose[3:]))
        rotation = self.maximum_local_radius * chord * np.sqrt(max(0.0, 4 - chord * chord))
        normalization = quaternion_normalization_bound(
            np.asarray(needle_pose, dtype=np.float64)[3:], self.maximum_local_radius
        )
        deformation = float(np.linalg.norm(positions - self.rest, axis=1).max())
        return float(self.endpoint_clearance - translation - rotation - normalization - deformation)
