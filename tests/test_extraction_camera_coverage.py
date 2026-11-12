"""Synthetic pinhole fixtures check geometry only, without any render or physics."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "extraction_camera_probe", Path(__file__).resolve().parents[1] / "scripts/check_extraction_camera_coverage.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_opengl_pixel_axes_and_capsule_radius_screen_differ_from_centerline_only():
    k = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    points = np.array([[[0, 0.1, -1], [0.49, 0, -1]]])
    narrow = probe.screen_capsules(points, k, 101, 101, 0.001)
    assert narrow["centerline_u_range"] == [50, 99]
    assert narrow["centerline_v_range"] == [40, 50]
    assert narrow["sampled_phases_with_capsule_outside_frustum"] == 0
    assert probe.screen_capsules(points, k, 101, 101, 0.02)["sampled_phases_with_capsule_outside_frustum"] == 1


def test_a_phase_behind_camera_cannot_be_reported_as_covered():
    k = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    with pytest.raises(ValueError, match="optical plane"):
        probe.screen_capsules(np.array([[[0, 0, 1], [0.1, 0, 1]]]), k, 101, 101, 0.001)
