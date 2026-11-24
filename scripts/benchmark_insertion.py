"""Measure the real physical grasp insertion, including its normal observations.

Run without --annotate for headless throughput, then with --annotate under
Nsight to inspect the work. The default measured window covers frames 102:270
(1.7--4.5 s), after startup/settling. It includes controller, simulation and
normal observations, but no window drawing. No training is required.
"""

from __future__ import annotations

import argparse
import cProfile
import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import time
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

# Match spawned workers and avoid unrelated BLAS thread-pool contention.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

DOMAIN = "suturebot-insertion"
ROOT = Path(__file__).resolve().parents[1]
COUNTER_FIELDS = (
    "surface_pc_applications",
    "surface_pc_selection_changes",
    "surface_pc_graph_captures",
    "surface_pc_graph_launches",
    "surface_pc_native_mass_fallbacks",
    "fem_graph_captures",
    "fem_graph_launches",
    "coupling_graph_captures",
    "coupling_graph_launches",
    "coupling_graph_fallbacks",
    "coupling_graph_verifications",
    "host_force_graph_captures",
    "host_force_graph_launches",
    "host_force_graph_fallbacks",
    "host_force_primal_reuses",
    "trial_prepare_graph_captures",
    "trial_prepare_graph_launches",
    "phase_predictor_attempts",
    "phase_predictor_commits",
    "phase_predictor_invalidations",
    "native_batches",
    "native_general_intervals",
    "native_transfer_graph_captures",
    "native_transfer_graph_launches",
    "native_transfer_readbacks",
    "native_transfer_repeated_readbacks",
    "native_transfer_uploads",
)


def serializable(value):
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serializable(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def optimization_counters(observation, scene=None):
    """Read published host counters only; older solver reports remain usable."""
    diagnostics = observation.get("diagnostics", {})
    result = {name: int(diagnostics[name]) for name in COUNTER_FIELDS if name in diagnostics}
    thread = observation.get("thread_diagnostics", {})
    result.update(
        {f"thread_{name}": int(thread[name]) for name in ("graph_captures", "graph_launches") if name in thread}
    )
    coupler = getattr(scene, "coupler", None)
    forces = getattr(coupler, "_host_trial_forces", None)
    if hasattr(forces, "primal_reuses"):
        result["host_force_primal_reuses"] = int(forces.primal_reuses)
    preconditioner = getattr(coupler, "_shaft_preconditioner", None)
    if hasattr(preconditioner, "native_mass_fallbacks"):
        result["native_mass_fallbacks"] = int(preconditioner.native_mass_fallbacks)
    return result


def aggregate(rows, envs):
    if not rows:
        return None
    wall = sum(r["wall_s"] for r in rows)
    simulated = sum(r["physical_delta_s"] for r in rows)
    values = np.asarray([r["wall_s"] for r in rows])
    return {
        "frames": len(rows),
        "wall_s": wall,
        "physical_s_per_scene": simulated,
        "fps_per_scene": len(rows) / wall,
        "env_steps_per_s": envs * len(rows) / wall,
        "real_time_factor_per_scene": simulated / wall,
        "equivalent_60hz_fps_per_scene": 60 * simulated / wall,
        "wall_ms_p50_p95_max": (1000 * np.quantile(values, [0.5, 0.95, 1])).tolist(),
        "phase_wall_s": {
            key: sum(r.get(key, 0.0) for r in rows)
            for key in ("controller_s", "action_s", "physics_s", "observe_s", "pool_step_s")
        },
        "coupling_evaluations": (
            sum(r["coupling_evaluations"] for r in rows)
            if all(r.get("coupling_evaluations") is not None for r in rows)
            else None
        ),
        "accepted_substeps": sum(r["accepted_substeps"] for r in rows),
        "optimization_counter_deltas": {
            name: sum(row.get("optimization_counter_deltas", {}).get(name, 0) for row in rows)
            for name in sorted({name for row in rows for name in row.get("optimization_counter_deltas", {})})
        },
    }


def require_complete_frame(before, after, frame_dt):
    """A stopped worker must never count as a successful fast simulation step."""
    deltas = [
        current["diagnostics"]["physical_time_s"] - previous["diagnostics"]["physical_time_s"]
        for previous, current in zip(before, after, strict=True)
    ]
    if any(not np.isfinite(delta) or delta < frame_dt - 1e-9 for delta in deltas):
        raise RuntimeError(
            f"Workers did not advance a complete physical frame: {deltas}; stopped frames are not throughput"
        )


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--capture-start", type=int, default=102)
    parser.add_argument("--capture-stop", type=int, default=270)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--pool", action="store_true", help="Use the viewer's IPC path even for one scene")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--annotate", action="store_true", help="Enable Nsight NVTX ranges; requires nvtx")
    parser.add_argument("--cprofile", type=Path)
    parser.add_argument(
        "--capture-diagnostics", action="store_true", help="Count exact FEM graph key changes without wrapping FEM step"
    )
    parser.add_argument(
        "--compact-observations",
        action="store_true",
        help="Omit tissue arrays; changes the measured observation workload",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=4,
        help="Outer FEM/thread intervals per control frame; keep fixed for comparisons",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow intentionally shortened timing runs without exit/arc completion",
    )
    parser.add_argument(
        "--example-argument",
        action="append",
        default=[],
        help="Forward one source option, e.g. --example-argument=--fem-tolerance=1e-5",
    )
    return parser


def validate_options(args):
    if not 0 <= args.capture_start < args.capture_stop <= args.frames or args.envs < 1 or args.substeps < 1:
        raise ValueError("Require 0 <= capture-start < capture-stop <= frames, envs >= 1 and substeps >= 1")
    if args.annotate and (args.pool or args.envs > 1):
        raise ValueError("NVTX internal annotations currently require the direct single-scene path")
    if args.capture_diagnostics and (args.pool or args.envs > 1):
        raise ValueError("FEM graph-key diagnostics require the direct single-scene path")


def load_instrumentation(nvtx):
    """Use the bundled solver's profiling helper, independently of install layout."""
    runner_path = ROOT / "third_party" / "newton-solver-suturebot" / "nsys" / "runner.py"
    if not runner_path.is_file():
        raise FileNotFoundError(f"Missing bundled profiling helper: {runner_path}; initialize the Git submodule")
    spec = importlib.util.spec_from_file_location("_suturebot_nsys_runner", runner_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load profiling helper: {runner_path}")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner.Instrumentation("newton_solver_suturebot", nvtx)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        validate_options(args)
    except ValueError as error:
        cli.error(str(error))
    args.output = args.output.expanduser().resolve()
    if args.cprofile is not None:
        args.cprofile = args.cprofile.expanduser().resolve()
    nvtx = None
    if args.annotate:
        try:
            import nvtx
        except ModuleNotFoundError:
            cli.error(
                "--annotate requires optional package nvtx; install the solver's profiling extra or omit --annotate"
            )

    # Keep --help and option validation independent of a CUDA runtime.
    import warp as wp
    from isaaclab_suturebot.procedural import ProceduralGraspController
    from newton_solver_suturebot.parallel import (
        ParallelSutureScenes,
        SutureSceneConfig,
        _apply_action,
        _geometry,
        _make_scene,
        _observe,
    )

    def annotate(name):
        return nvtx.annotate(name, domain=DOMAIN) if nvtx is not None else nullcontext()

    if args.annotate:
        # Check the optional helper before constructing a physical scene.
        instrumentation = load_instrumentation(nvtx)
    else:
        instrumentation = None
    cfg = SutureSceneConfig(
        device=args.device,
        control_mode="physical_grasp",
        substeps=args.substeps,
        example_arguments=tuple(args.example_argument),
    )
    report = {
        "schema": 1,
        "config": dataclasses.asdict(cfg),
        "environment_count": args.envs,
        "annotated": args.annotate,
        "pool": args.pool or args.envs > 1,
        "include_tissue": not args.compact_observations,
        "status": "initializing",
        "capture_frames": [args.capture_start, args.capture_stop],
        "rows": [],
        "versions": {p: importlib.metadata.version(p) for p in ("warp-lang", "newton", "mujoco", "numpy")},
        "scope": "Physical jaw grasp, articulated fixed trocar IK, FEM tissue and thread; no training or pose overwrite",
        "timing_note": "Headless controller + physics + observations, excluding drawing and report-file I/O. The loaded window excludes initialization and early warmup frames; new branches may still compile. Phase times include asynchronous submission and waits, not isolated GPU execution time. NVTX/cProfile/Nsight add overhead; measure throughput separately without instrumentation.",
        "counter_note": "Row and window solver counters, including accepted_substeps, describe scene 0. Final counters include all scenes. coupling_evaluations is unavailable (null) for the pool path. Other missing counters were not exposed by that solver/path; zero means measured zero. Primal-reuse and native-metric fallback counters are additionally available on supported direct single-scene runs. Repeated native readbacks are a subset of total readbacks: they transfer only the changing needle wrench and still synchronize with its device producer.",
    }
    write_report(args.output, report)
    start = time.perf_counter()
    capture = None
    profiler = cProfile.Profile() if args.cprofile else None
    scene = None
    try:
        with ExitStack() as stack:
            if report["pool"]:
                pool = stack.enter_context(
                    ParallelSutureScenes(cfg, num_envs=args.envs, log_dir=args.output.parent / "workers")
                )
                obs, geometry = pool.observe(include_tissue=report["include_tissue"]), pool.geometry()
            else:
                scene = _make_scene(cfg, 0)
                stack.callback(scene.viewer.close)
                obs, geometry = [_observe(scene, 0, include_tissue=report["include_tissue"])], _geometry(scene, cfg)
                if instrumentation is not None:
                    instrumentation.install()
                    stack.callback(instrumentation.restore)
                    report["annotated_methods"] = instrumentation.labels
            capture_debug = {
                "calls": 0,
                "dt_hex_counts": Counter(),
                "changed_fields": Counter(),
                "changes": [],
                "key_mismatches": 0,
            }
            if scene is not None and args.capture_diagnostics:
                coupler = scene.coupler
                original_key = coupler._fem_capture_key
                field_names = (
                    "dt",
                    "maxiter",
                    "tolerance",
                    "use_cuda_graph",
                    "min_stretch",
                    "max_stretch",
                    "linear_damping",
                    "linear_solver_id",
                )
                previous_key = [None]

                def capture_key(*values, **keywords):
                    key = original_key(*values, **keywords)
                    capture_debug["calls"] += 1
                    if key is not None:
                        capture_debug["dt_hex_counts"][float(key[0]).hex()] += 1
                        old = previous_key[0]
                        if old is not None and old != key:
                            changed = [name for name, a, b in zip(field_names, old, key, strict=True) if a != b]
                            capture_debug["changed_fields"].update(changed)
                            if len(capture_debug["changes"]) < 30:
                                capture_debug["changes"].append(
                                    {
                                        "call": capture_debug["calls"],
                                        "changed": changed,
                                        "old_dt": old[0],
                                        "dt": key[0],
                                        "old_tolerance": old[2],
                                        "tolerance": key[2],
                                        "old_linear_solver": old[-1],
                                        "linear_solver": key[-1],
                                    }
                                )
                        if key != coupler._fem_graph_signature:
                            capture_debug["key_mismatches"] += 1
                        previous_key[0] = key
                    return key

                coupler._fem_capture_key = capture_key
                stack.callback(setattr, coupler, "_fem_capture_key", original_key)
                report["capture_diagnostics"] = capture_debug
            controller = ProceduralGraspController(geometry, cfg)
            report["initialization_s"] = time.perf_counter() - start
            report["initial_diagnostics"] = obs[0]["diagnostics"]
            report["initial_optimization_counters"] = optimization_counters(obs[0], scene)
            report["particle_count"] = len(geometry["tissue_rest_positions"])
            report["tetrahedron_count"] = len(geometry["tissue_tetrahedra"])
            report["status"] = "running"
            write_report(args.output, report)
            print(
                json.dumps({"initialized_s": report["initialization_s"], "capture_frames": report["capture_frames"]}),
                flush=True,
            )
            previous_evaluations = 0
            for frame in range(args.frames):
                if frame == args.capture_start:
                    wp.synchronize()
                    capture = annotate("profile")
                    capture.__enter__()
                    if profiler:
                        profiler.enable()
                before_observations = obs
                before = obs[0]["diagnostics"]
                before_optimizations = optimization_counters(obs[0], scene)
                before_captures = before["fem_graph_captures"]
                before_mismatches = capture_debug["key_mismatches"]
                row = {"frame": frame, "physical_start_s": before["physical_time_s"]}
                tick = time.perf_counter()
                with annotate(f"frame:{frame}"):
                    stamp = time.perf_counter()
                    with annotate("controller"):
                        actions = controller(obs)
                    row["controller_s"] = time.perf_counter() - stamp
                    row["phase"] = controller.report()[0]["phase"]
                    if scene is not None:
                        stamp = time.perf_counter()
                        with annotate("action"):
                            _apply_action(scene, cfg, actions[0])
                        row["action_s"] = time.perf_counter() - stamp
                        stamp = time.perf_counter()
                        with annotate("physics"):
                            scene.step()
                        row["physics_s"] = time.perf_counter() - stamp
                        stamp = time.perf_counter()
                        with annotate("observe"):
                            obs = [_observe(scene, 0, include_tissue=report["include_tissue"])]
                        row["observe_s"] = time.perf_counter() - stamp
                        scene.actual_tip_history.clear()
                    else:
                        stamp = time.perf_counter()
                        with annotate("pool_step"):
                            obs = pool.step(actions, include_tissue=report["include_tissue"])
                        row["pool_step_s"] = time.perf_counter() - stamp
                row["wall_s"] = time.perf_counter() - tick
                after = obs[0]["diagnostics"]
                row["optimization_counters"] = optimization_counters(obs[0], scene)
                row["optimization_counter_deltas"] = {
                    name: value - before_optimizations.get(name, 0)
                    for name, value in row["optimization_counters"].items()
                }
                row.update(
                    physical_delta_s=after["physical_time_s"] - before["physical_time_s"],
                    accepted_substeps=after["accepted_physics_steps"] - before["accepted_physics_steps"],
                    entries=after["entry_count"],
                    exits=after["exit_count"],
                    last_coupling_iterations=after["last_coupling_attempt_iterations"],
                    coupling_residual_N=after["last_coupling_attempt_residual_N"],
                    fem_graph_captures_delta=after["fem_graph_captures"] - before_captures,
                    fem_graph_key_mismatches=capture_debug["key_mismatches"] - before_mismatches,
                    fem_graph_launches=after["fem_graph_launches"],
                    coupling_graph_launches=after["coupling_graph_launches"],
                    coupling_graph_fallbacks=after["coupling_graph_fallbacks"],
                    step_refinements=after["step_refinements"],
                )
                if scene is not None:
                    evaluations = scene.coupler.evaluations
                    row["coupling_evaluations"] = evaluations - previous_evaluations
                    previous_evaluations = evaluations
                    row["last_fem_cg_iterations"] = scene.solver.last_cg_iters
                    row["native_solver_niter"] = scene.rigid_solver.mj_data.solver_niter.tolist()
                report["rows"].append(row)
                if frame + 1 == args.capture_stop:
                    wp.synchronize()
                    if profiler:
                        profiler.disable()
                    if capture:
                        capture.__exit__(None, None, None)
                        capture = None
                if frame % 30 == 29 or any(o["diagnostics"]["failure_reason"] for o in obs):
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in ("frame", "phase", "wall_s", "entries", "exits", "last_coupling_iterations")
                            }
                        ),
                        flush=True,
                    )
                    write_report(args.output, report)
                if any(o["diagnostics"]["failure_reason"] for o in obs):
                    raise RuntimeError(str([o["diagnostics"]["failure_reason"] for o in obs]))
                require_complete_frame(before_observations, obs, cfg.frame_dt)
            wp.synchronize()
            controller(obs)
            report["controller"] = controller.report()
            report["final_diagnostics"] = [o["diagnostics"] for o in obs]
            report["final_optimization_counters"] = [optimization_counters(observation, scene) for observation in obs]
            report["physical_passed"] = all(
                o["diagnostics"]["entry_count"] >= 1
                and o["diagnostics"]["exit_count"] >= 1
                and not o["diagnostics"]["failure_reason"]
                for o in obs
            ) and all(r["commanded_arc_complete"] and r["phase"] == "holding" for r in controller.report())
            if not report["physical_passed"] and not args.allow_incomplete:
                raise RuntimeError("Insertion failed entry/exit or held-grasp arc completion checks")
            report["status"] = "complete"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        if profiler:
            profiler.disable()
            args.cprofile.parent.mkdir(parents=True, exist_ok=True)
            profiler.dump_stats(str(args.cprofile))
        if capture:
            capture.__exit__(None, None, None)
        rows = report["rows"]
        report["performance"] = {
            "all": aggregate(rows, args.envs),
            "loaded_window": aggregate(rows[args.capture_start : args.capture_stop], args.envs),
            "by_phase": {
                phase: aggregate([r for r in rows if r["phase"] == phase], args.envs)
                for phase in sorted({r["phase"] for r in rows})
            },
        }
        write_report(args.output, report)
        print(
            json.dumps(
                serializable(
                    {
                        "status": report["status"],
                        "performance": report["performance"],
                        "physical_passed": report.get("physical_passed"),
                    }
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
