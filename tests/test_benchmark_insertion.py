"""Benchmark accounting must not confuse completed frames with physical speed."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_insertion.py"
SPEC = importlib.util.spec_from_file_location("benchmark_insertion", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def test_default_window_keeps_the_reference_physical_workload():
    args = benchmark.parser().parse_args(["--output", "report.json"])
    benchmark.validate_options(args)
    assert (args.frames, args.capture_start, args.capture_stop, args.envs, args.substeps) == (360, 102, 270, 1, 4)
    assert not (args.pool or args.compact_observations or args.allow_incomplete or args.annotate)


@pytest.mark.parametrize(
    "options",
    [
        ["--capture-start", "270"],
        ["--capture-stop", "361"],
        ["--envs", "0"],
        ["--substeps", "0"],
        ["--annotate", "--pool"],
        ["--capture-diagnostics", "--envs", "2"],
    ],
)
def test_invalid_timing_or_instrumentation_options_fail_before_scene_creation(options):
    args = benchmark.parser().parse_args(["--output", "report.json", *options])
    with pytest.raises(ValueError):
        benchmark.validate_options(args)


def test_throughput_uses_real_elapsed_physical_time_and_scene_count():
    rows = [
        {
            "wall_s": 0.02,
            "physical_delta_s": 1 / 60,
            "accepted_substeps": 4,
            "physics_s": 0.015,
            "coupling_evaluations": 7,
        },
        {
            "wall_s": 0.03,
            "physical_delta_s": 1 / 120,
            "accepted_substeps": 2,
            "physics_s": 0.025,
            "coupling_evaluations": 9,
        },
    ]
    result = benchmark.aggregate(rows, envs=8)
    assert result["frames"] == 2
    assert result["fps_per_scene"] == pytest.approx(40)
    assert result["env_steps_per_s"] == pytest.approx(320)
    assert result["real_time_factor_per_scene"] == pytest.approx(0.5)
    assert result["equivalent_60hz_fps_per_scene"] == pytest.approx(30)
    assert result["phase_wall_s"]["physics_s"] == pytest.approx(0.04)
    assert result["accepted_substeps"] == 6
    assert result["coupling_evaluations"] == 16
    assert benchmark.aggregate([], envs=1) is None


def test_reports_are_valid_json_even_after_a_nonfinite_simulation_failure(tmp_path):
    output = tmp_path / "nested" / "report.json"
    benchmark.write_report(output, {"status": "failed", "values": np.array([np.nan, np.inf, 1.0])})
    assert json.loads(output.read_text()) == {"status": "failed", "values": [None, None, 1.0]}
    assert not output.with_suffix(".json.tmp").exists()


def test_missing_pool_evaluations_are_unknown_instead_of_zero():
    row = {"wall_s": 0.02, "physical_delta_s": 1 / 60, "accepted_substeps": 4}
    assert benchmark.aggregate([row], envs=8)["coupling_evaluations"] is None
    assert benchmark.aggregate([row, {**row, "coupling_evaluations": 3}], envs=8)["coupling_evaluations"] is None
    assert benchmark.aggregate([{**row, "coupling_evaluations": 0}], envs=1)["coupling_evaluations"] == 0


def test_optional_profiling_helper_reports_a_missing_submodule(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="initialize the Git submodule"):
        benchmark.load_instrumentation(None)


def test_a_stopped_secondary_worker_cannot_be_reported_as_throughput():
    before = [{"diagnostics": {"physical_time_s": 0.0}} for _ in range(2)]
    after = [{"diagnostics": {"physical_time_s": 1 / 60}} for _ in range(2)]
    benchmark.require_complete_frame(before, after, 1 / 60)
    after[1]["diagnostics"]["physical_time_s"] = 0
    with pytest.raises(RuntimeError, match="stopped frames are not throughput"):
        benchmark.require_complete_frame(before, after, 1 / 60)


def test_new_counters_do_not_fabricate_measurements_for_older_reports():
    old = {"diagnostics": {"fem_graph_captures": 3, "fem_graph_launches": 10}}
    assert benchmark.optimization_counters(old) == {"fem_graph_captures": 3, "fem_graph_launches": 10}
    current = {
        "diagnostics": {
            "host_force_graph_launches": 9,
            "host_force_primal_reuses": 2,
            "trial_prepare_graph_captures": 2,
            "trial_prepare_graph_launches": 6,
            "phase_predictor_attempts": 12,
            "phase_predictor_commits": 16,
            "phase_predictor_invalidations": 3,
            "native_transfer_readbacks": 7,
            "native_transfer_repeated_readbacks": 5,
        },
        "thread_diagnostics": {"graph_captures": 2, "graph_launches": 4},
    }
    scene = SimpleNamespace(
        coupler=SimpleNamespace(
            _host_trial_forces=SimpleNamespace(primal_reuses=2),
            _shaft_preconditioner=SimpleNamespace(native_mass_fallbacks=0),
        )
    )
    expected = {
        "host_force_graph_launches": 9,
        "native_transfer_readbacks": 7,
        "native_transfer_repeated_readbacks": 5,
        "thread_graph_captures": 2,
        "thread_graph_launches": 4,
        "host_force_primal_reuses": 2,
        "trial_prepare_graph_captures": 2,
        "trial_prepare_graph_launches": 6,
        "phase_predictor_attempts": 12,
        "phase_predictor_commits": 16,
        "phase_predictor_invalidations": 3,
    }
    # Worker reports have no local scene object; their public counters suffice.
    assert benchmark.optimization_counters(current) == expected
    assert benchmark.optimization_counters(current, scene) == {**expected, "native_mass_fallbacks": 0}
    # Before publication, a direct scene could still supply the reuse counter.
    assert benchmark.optimization_counters(old, scene) == {
        "fem_graph_captures": 3,
        "fem_graph_launches": 10,
        "host_force_primal_reuses": 2,
        "native_mass_fallbacks": 0,
    }


def test_window_counter_deltas_sum_only_the_measured_rows():
    rows = [
        {
            "wall_s": 0.01,
            "physical_delta_s": 1 / 60,
            "accepted_substeps": 4,
            "optimization_counter_deltas": {"native_transfer_readbacks": 3, "host_force_primal_reuses": 2},
        },
        {
            "wall_s": 0.02,
            "physical_delta_s": 1 / 60,
            "accepted_substeps": 4,
            "optimization_counter_deltas": {"native_transfer_readbacks": 5, "host_force_primal_reuses": 0},
        },
    ]
    assert benchmark.aggregate(rows[1:], envs=1)["optimization_counter_deltas"] == {
        "host_force_primal_reuses": 0,
        "native_transfer_readbacks": 5,
    }
