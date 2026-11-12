"""Terminal reporting preserves measured quantities without promoting success."""

import json

import numpy as np

from isaaclab_suturebot.terminal_evidence import terminal_evidence


def test_measurements_are_signed_unrounded_copies_with_separate_speed_units():
    observation = {
        "needle_velocity": np.array([0.003, 0.004, 0, 0, 6, 8]),
        "diagnostics": {"engaged_track_length_m": 0.0000123, "status": "inside"},
    }
    metrics = {"extraction_clearance_lower_bound_m": np.array([0.01, -0.000123456789])}
    result = terminal_evidence(observation, metrics, 1)
    observation["needle_velocity"][:] = 99
    observation["diagnostics"]["engaged_track_length_m"] = 0
    metrics["extraction_clearance_lower_bound_m"][:] = 99
    assert result == {
        "extraction_clearance_lower_bound_m": -0.000123456789,
        "linear_speed_m_s": 0.005,
        "angular_speed_rad_s": 10.0,
        "engaged_track_length_m": 0.0000123,
        "status": "inside",
    }
    json.dumps(result, allow_nan=False)


def test_unavailable_or_nonfinite_measurements_are_not_zero_clearance_or_speed():
    observation = {"needle_velocity": [np.nan, 0, 0, 0, 0, np.inf], "diagnostics": {}}
    for metrics in ({}, {"extraction_clearance_lower_bound_m": [np.nan]}):
        result = terminal_evidence(observation, metrics, 0)
        assert all(value is None for value in result.values())
        json.dumps(result, allow_nan=False)
