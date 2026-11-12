"""A reachable grasp center can still be buried inside the pad."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "psm_grasp_clearance", Path(__file__).parents[1] / "scripts/check_psm_grasp_clearance.py"
)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)

VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def test_inside_and_outside_are_distinct_even_with_positive_surface_distances():
    translation = np.array([0.07, -0.12, 0.03])
    points = np.array([[0.1, 0.1, 0.1], [0.8, 0.8, 0.8]])
    distances, winding = screen.screen_points(points + translation, VERTICES + translation, FACES)
    np.testing.assert_allclose(distances, [0.1, 1.4 / np.sqrt(3)], atol=1e-12)
    np.testing.assert_allclose(np.abs(winding), [1, 0], atol=1e-12)


def test_an_open_surface_cannot_establish_inside_status():
    with pytest.raises(ValueError, match="closed"):
        screen.screen_points([[0.1, 0.1, 0.1]], VERTICES, FACES[:-1])


def test_nonfinite_grasp_center_is_rejected():
    with pytest.raises(ValueError, match="Finite"):
        screen.screen_points([[np.nan, 0, 0]], VERTICES, FACES)
