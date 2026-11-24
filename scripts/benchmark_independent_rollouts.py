"""Measure independent procedural suturing rollouts in spawned worker processes.

This benchmark keeps the current physical scene, controller and observations,
but each worker advances its own feedback loop without a barrier every frame.
Workers rendezvous at frames 102 and 270 only. The default workload is the same
360 control frames, four substeps and full observations as benchmark_insertion.py.

The loaded interval includes each worker's controller, physics, observations and
frame checks. Aggregate throughput is N * 168 / (max(finish_i) - min(start_i));
the report also gives N * 168 / max(finish_i - start_i) and release skew. Both
exclude initialization and barrier waits. This is independent procedural
collection, not a synchronous vector-policy API or a viewer FPS measurement.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import math
import multiprocessing as mp
import os
import queue
import time
import traceback
from pathlib import Path

# Spawn imports this module before worker_main. Preserve the worker's one-thread
# numerical-library budget before the sibling benchmark imports NumPy.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

if __package__:
    from . import benchmark_insertion as benchmark
else:
    import benchmark_insertion as benchmark

ROOT = Path(__file__).resolve().parents[1]


def require_checkout_source(symbol, relative_path):
    """Reject an installed package that differs from the checkout being hashed."""
    expected = (ROOT / relative_path).resolve()
    actual = Path(inspect.getfile(symbol)).resolve()
    if actual != expected:
        raise RuntimeError(f"Expected source {expected}, imported {actual}; install this checkout in editable mode")


@dataclasses.dataclass(frozen=True)
class Options:
    device: str = "cuda:0"
    substeps: int = 4
    include_tissue: bool = True
    example_arguments: tuple[str, ...] = ()
    frames: int = 360
    capture_start: int = 102
    capture_stop: int = 270
    timeout_s: float = 3600.0

    def __post_init__(self):
        if not 0 <= self.capture_start < self.capture_stop <= self.frames or self.substeps < 1:
            raise ValueError("Require 0 <= capture_start < capture_stop <= frames and positive substeps")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")


def completion_checks(observation, controller, *, initial_time, expected_duration):
    """Require physical events and a completed held-grasp arc in the final state."""
    diagnostic = observation["diagnostics"]
    finite_keys = ("needle_pose", "needle_velocity", "thread_positions", "gripper_target_pose")
    return {
        "entry": diagnostic["entry_count"] >= 1,
        "exit": diagnostic["exit_count"] >= 1,
        "no_solver_failure": not diagnostic["failure_reason"],
        "commanded_arc_complete": controller["commanded_arc_complete"],
        "holding": controller["phase"] == "holding",
        "finite_final_observations": all(
            key in observation and np.isfinite(observation[key]).all() for key in finite_keys
        ),
        "full_physical_duration": math.isclose(
            diagnostic["physical_time_s"] - initial_time, expected_duration, rel_tol=1e-9, abs_tol=1e-9
        ),
    }


class PhysicsRuntime:
    """A worker-owned instance of the exact current direct benchmark workload."""

    def __init__(self, options, env_id):
        import warp as wp
        from newton_solver_suturebot.parallel import (
            SutureSceneConfig,
            _apply_action,
            _geometry,
            _make_scene,
            _observe,
        )

        from isaaclab_suturebot.procedural import ProceduralGraspController
        from isaaclab_suturebot.scaling import asset_fingerprint, runtime_identity

        self.wp = wp
        self.options, self.env_id = options, env_id
        self.asset_fingerprint = asset_fingerprint
        require_checkout_source(
            ProceduralGraspController,
            "third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/_grasp_procedure.py",
        )
        require_checkout_source(
            SutureSceneConfig, "third_party/newton-solver-suturebot/src/newton_solver_suturebot/parallel.py"
        )
        self.config = SutureSceneConfig(
            device=options.device,
            control_mode="physical_grasp",
            substeps=options.substeps,
            example_arguments=options.example_arguments,
        )
        self.scene = _make_scene(self.config, env_id)
        try:
            self.apply_action, self.observe = _apply_action, _observe
            self.observations = [_observe(self.scene, env_id, include_tissue=options.include_tissue)]
            geometry = _geometry(self.scene, self.config)
            self.controller = ProceduralGraspController(geometry, self.config)
            self.initial_time = self.observations[0]["diagnostics"]["physical_time_s"]
            self.previous_evaluations = self.scene.coupler.evaluations
            self.metadata = benchmark.serializable(
                {
                    "config": dataclasses.asdict(self.config),
                    "runtime": runtime_identity(self.config),
                    "initial_diagnostics": self.observations[0]["diagnostics"],
                    "initial_optimization_counters": benchmark.optimization_counters(self.observations[0], self.scene),
                    "particle_count": len(geometry["tissue_rest_positions"]),
                    "tetrahedron_count": len(geometry["tissue_tetrahedra"]),
                    "insertion_plan": geometry["insertion_plan"],
                    "fixture_layout": geometry.get("fixture_layout"),
                }
            )
        except BaseException:
            self.scene.viewer.close()
            raise

    def synchronize(self):
        self.wp.synchronize()

    def step(self, frame):
        self.frame = frame
        before_observations = self.observations
        before = before_observations[0]["diagnostics"]
        counters_before = benchmark.optimization_counters(before_observations[0], self.scene)
        row = {"frame": frame, "physical_start_s": before["physical_time_s"]}
        tick = time.perf_counter()
        stamp = time.perf_counter()
        actions = self.controller(before_observations)
        row["controller_s"] = time.perf_counter() - stamp
        row["phase"] = self.controller.report()[0]["phase"]
        stamp = time.perf_counter()
        self.apply_action(self.scene, self.config, actions[0])
        row["action_s"] = time.perf_counter() - stamp
        stamp = time.perf_counter()
        self.scene.step()
        row["physics_s"] = time.perf_counter() - stamp
        stamp = time.perf_counter()
        self.observations = [self.observe(self.scene, self.env_id, include_tissue=self.options.include_tissue)]
        row["observe_s"] = time.perf_counter() - stamp
        self.scene.actual_tip_history.clear()
        row["wall_s"] = time.perf_counter() - tick
        after = self.observations[0]["diagnostics"]
        counters_after = benchmark.optimization_counters(self.observations[0], self.scene)
        evaluations = self.scene.coupler.evaluations
        row.update(
            physical_delta_s=after["physical_time_s"] - before["physical_time_s"],
            accepted_substeps=after["accepted_physics_steps"] - before["accepted_physics_steps"],
            entries=after["entry_count"],
            exits=after["exit_count"],
            last_coupling_iterations=after["last_coupling_attempt_iterations"],
            coupling_residual_N=after["last_coupling_attempt_residual_N"],
            step_refinements=after["step_refinements"],
            coupling_evaluations=evaluations - self.previous_evaluations,
            last_fem_cg_iterations=self.scene.solver.last_cg_iters,
            optimization_counter_deltas={
                name: value - counters_before.get(name, 0) for name, value in counters_after.items()
            },
        )
        self.previous_evaluations = evaluations
        if after["failure_reason"]:
            raise RuntimeError(str(after["failure_reason"]))
        benchmark.require_complete_frame(before_observations, self.observations, self.config.frame_dt)
        return row

    def finish(self):
        # Run final integrity checks outside the timed 360-frame loop.
        self.scene.test_final()
        self.controller(self.observations)
        observation = self.observations[0]
        diagnostic = observation["diagnostics"]
        controller = self.controller.report()[0]
        checks = completion_checks(
            observation,
            controller,
            initial_time=self.initial_time,
            expected_duration=self.options.frames * self.config.frame_dt,
        )
        checks["tissue_and_rigid_integrity"] = True  # scene.test_final() above raises on failure.
        checks["physical_assets_unchanged"] = self.asset_fingerprint(self.config) == self.metadata["runtime"]["assets"]
        if not all(checks.values()):
            raise RuntimeError(f"Final physical checks failed: {checks}; controller={controller}")
        return benchmark.serializable(
            {
                "physical_passed": True,
                "checks": checks,
                "controller": controller,
                "final_diagnostics": diagnostic,
                "final_optimization_counters": benchmark.optimization_counters(observation, self.scene),
                "minimum_tissue_J": float(self.scene._integrity_result.numpy()[2]),
            }
        )

    def close(self):
        self.scene.viewer.close()


def run_rollout(runtime, options, start_barrier, end_barrier, emit, clock=time.perf_counter):
    """Execute one feedback loop; no IPC or barriers occur between loaded frames."""
    result = {"rows": [], "whole_started_s": clock()}
    for frame in range(options.frames):
        if frame == options.capture_start:
            runtime.synchronize()
            stamp = clock()
            emit("loaded_ready", {"at_s": stamp})
            start_barrier.wait(options.timeout_s)
            result["loaded_started_s"] = clock()
            result["start_barrier_wait_s"] = result["loaded_started_s"] - stamp
        result["rows"].append(runtime.step(frame))
        if frame + 1 == options.capture_stop:
            runtime.synchronize()
            result["loaded_finished_s"] = clock()
            emit("loaded_complete", {"at_s": result["loaded_finished_s"]})
            end_barrier.wait(options.timeout_s)
            result["end_barrier_wait_s"] = clock() - result["loaded_finished_s"]
    runtime.synchronize()
    result["whole_finished_s"] = clock()
    result["loaded_duration_s"] = result["loaded_finished_s"] - result["loaded_started_s"]
    result["whole_duration_s"] = result["whole_finished_s"] - result["whole_started_s"]
    stamp = clock()
    result.update(runtime.finish())
    result["final_validation_s"] = clock() - stamp
    return result


def worker_main(options, env_id, start_barrier, end_barrier, messages, log_path, runtime_factory=PhysicsRuntime):
    """Own all mutable scene/controller state; failures release waiting peers."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    runtime, log = None, None
    started = time.perf_counter()

    def emit(kind, payload):
        messages.put({"kind": kind, "env_id": env_id, "pid": os.getpid(), **payload})

    try:
        if log_path is not None:
            log = open(log_path, "w", buffering=1)
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
        runtime = runtime_factory(options, env_id)
        runtime.synchronize()
        initialized = time.perf_counter()
        metadata = runtime.metadata
        emit("initialized", {"at_s": initialized, "initialization_s": initialized - started, "metadata": metadata})
        result = run_rollout(runtime, options, start_barrier, end_barrier, emit)
        result.update(initialization_s=initialized - started, initialized_s=initialized, metadata=metadata)
        result = benchmark.serializable(result)
        emit("complete", {"result": result})
    except BaseException:
        start_barrier.abort()
        end_barrier.abort()
        emit("failed", {"frame": getattr(runtime, "frame", None), "error": traceback.format_exc()})
    finally:
        if runtime is not None:
            runtime.close()
        if log is not None:
            log.close()


def quantiles(values):
    return dict(zip(("p50", "p95", "max"), np.quantile(values, (0.5, 0.95, 1)).tolist(), strict=True))


def summarize(worlds, options, count):
    """Count completed physical work only; wall clocks are host-monotonic."""
    if count < 1:
        raise ValueError("Worker count must be positive")
    if len(worlds) != count or {world["env_id"] for world in worlds} != set(range(count)):
        raise ValueError("Every distinct expected worker must complete before reporting throughput")
    if len({world["pid"] for world in worlds}) != count:
        raise ValueError("Workers must own distinct processes")
    for world in worlds:
        if not world["physical_passed"] or len(world["rows"]) != options.frames:
            raise ValueError("Failed or incomplete worlds are not throughput")
        if [row["frame"] for row in world["rows"]] != list(range(options.frames)):
            raise ValueError("Each worker must complete every frame exactly once")
        frame_dt = world["metadata"]["config"]["frame_dt"]
        if world["metadata"]["config"] != worlds[0]["metadata"]["config"]:
            raise ValueError("Every world must use the same workload configuration")
        if any(
            not math.isfinite(row["physical_delta_s"]) or row["physical_delta_s"] < frame_dt - 1e-9
            for row in world["rows"]
        ):
            raise ValueError("Incomplete physical steps are not throughput")
    starts = [world["loaded_started_s"] for world in worlds]
    finishes = [world["loaded_finished_s"] for world in worlds]
    durations = [end - start for start, end in zip(starts, finishes, strict=True)]
    whole_durations = [world["whole_finished_s"] - world["whole_started_s"] for world in worlds]
    makespan = max(finishes) - min(starts)
    if not all(math.isfinite(value) and value > 0 for value in (*durations, *whole_durations, makespan)):
        raise ValueError("Timings must be finite and positive")
    loaded_frames = options.capture_stop - options.capture_start
    rows = [row for world in worlds for row in world["rows"][options.capture_start : options.capture_stop]]
    return {
        "loaded": {
            "completed_world_steps": len(rows),
            "frames_per_world": loaded_frames,
            "wall_makespan_s": makespan,
            "max_world_duration_s": max(durations),
            "env_steps_per_s": len(rows) / makespan,
            "env_steps_per_s_from_max_world_duration": len(rows) / max(durations),
            "start_skew_s": max(starts) - min(starts),
            "world_duration_s": quantiles(durations),
            "physical_seconds_total": sum(row["physical_delta_s"] for row in rows),
            "accepted_substeps": sum(row["accepted_substeps"] for row in rows),
            "coupling_evaluations": sum(row["coupling_evaluations"] for row in rows),
            "optimization_counter_deltas": {
                name: sum(row["optimization_counter_deltas"].get(name, 0) for row in rows)
                for name in sorted({name for row in rows for name in row["optimization_counter_deltas"]})
            },
        },
        "whole_360": {
            "frames_per_world": options.frames,
            "completed_world_steps": count * options.frames,
            "wall_makespan_s": max(world["whole_finished_s"] for world in worlds)
            - min(world["whole_started_s"] for world in worlds),
            "world_duration_s": quantiles(whole_durations),
            "includes_start_and_end_barrier_waits": True,
        },
    }


def source_manifest():
    root = ROOT
    files = {Path(__file__).resolve(), root / "scripts/benchmark_insertion.py", root / "pyproject.toml"}
    for directory in (root / "src", root / "third_party/newton-solver-suturebot/src"):
        files.update(directory.rglob("*.py"))
    hashes = {}
    for path in sorted(files):
        label = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": hashes}


def supervise(options, count, log_dir, *, runtime_factory=PhysicsRuntime, on_event=None):
    """Start/cache-warm worker zero first, then run the remaining worlds together."""
    if count < 1:
        raise ValueError("Worker count must be positive")
    context = mp.get_context("spawn")
    start_barrier, end_barrier = context.Barrier(count), context.Barrier(count)
    messages = context.Queue()
    workers, complete, initialized, events = {}, {}, {}, []
    started = time.perf_counter()
    error = None

    def launch(env_id):
        path = None if log_dir is None else str(log_dir / f"worker-{env_id:03d}.log")
        process = context.Process(
            target=worker_main,
            args=(options, env_id, start_barrier, end_barrier, messages, path, runtime_factory),
            name=f"suture-rollout-{env_id}",
        )
        process.start()
        workers[env_id] = process

    try:
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
        launch(0)
        while len(complete) < count:
            if time.perf_counter() - started > options.timeout_s:
                raise TimeoutError(f"Rollouts exceeded {options.timeout_s:g} seconds")
            try:
                event = messages.get(timeout=0.1)
            except queue.Empty:
                crashed = [
                    (index, process.exitcode) for index, process in workers.items() if process.exitcode not in (None, 0)
                ]
                if crashed:
                    raise RuntimeError(f"Worker exited without a successful result: {crashed}") from None
                if workers and all(not process.is_alive() for process in workers.values()):
                    raise RuntimeError("Workers exited before all expected results arrived") from None
                continue
            event["received_s"] = time.perf_counter()
            kind, env_id = event["kind"], event["env_id"]
            events.append({key: value for key, value in event.items() if key not in ("result", "metadata")})
            if kind == "failed":
                raise RuntimeError(f"Worker {env_id} failed:\n{event['error']}")
            if kind == "initialized":
                initialized[env_id] = event["at_s"]
                if env_id == 0:
                    for index in range(1, count):
                        launch(index)
            elif kind == "complete":
                complete[env_id] = {"env_id": env_id, "pid": event["pid"], **event["result"]}
            if on_event is not None:
                on_event(events[-1])
    except BaseException as exception:
        error = repr(exception)
    finally:
        start_barrier.abort()
        end_barrier.abort()
        for process in workers.values():
            if error is not None and process.is_alive():
                process.terminate()
        for process in workers.values():
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
                error = error or "Worker did not exit after returning its result"
            if process.exitcode != 0:
                error = error or f"Worker {process.name} exited with code {process.exitcode}"
        messages.close()
        messages.join_thread()
    ended = time.perf_counter()
    result = {
        "status": "failed" if error else "complete",
        "physical_passed": error is None and len(complete) == count,
        "error": error,
        "supervisor_total_s": ended - started,
        "all_workers_initialized_s": max(initialized.values()) - started if len(initialized) == count else None,
        "events": events,
        "worlds": [complete[index] for index in sorted(complete)],
        "worker_exit_codes": {str(index): process.exitcode for index, process in workers.items()},
    }
    if error is None:
        try:
            result["performance"] = summarize(result["worlds"], options, count)
        except ValueError as exception:
            result.update(status="failed", physical_passed=False, error=str(exception))
    return result


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument(
        "--compact-observations", action="store_true", help="Omit tissue arrays; changes the measured workload"
    )
    parser.add_argument(
        "--example-argument", action="append", default=[], help="Forward a recorded source-example option"
    )
    parser.add_argument(
        "--timeout", type=float, default=3600.0, help="Maximum total worker run and barrier wait, in seconds"
    )
    return parser


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        options = Options(
            device=args.device,
            substeps=args.substeps,
            include_tissue=not args.compact_observations,
            example_arguments=tuple(args.example_argument),
            timeout_s=args.timeout,
        )
        if args.envs < 1:
            raise ValueError("envs must be positive")
    except ValueError as error:
        cli.error(str(error))
    output = args.output.expanduser().resolve()
    started = time.perf_counter()
    report = {
        "schema": 1,
        "status": "initializing",
        "options": dataclasses.asdict(options),
        "environment_count": args.envs,
        "source_manifest": source_manifest(),
        "versions": {name: importlib.metadata.version(name) for name in ("warp-lang", "newton", "mujoco", "numpy")},
        "mps_environment": {name: os.environ.get(name) for name in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_VISIBLE_DEVICES")},
        "scope": "Independent worker-local procedural feedback, same source scene/controller/observations; no rendering or training",
        "timing_note": "Loaded frames 102:270 include local controller, action, physics, normal observations and frame checks. Only two worker barriers; no per-frame IPC. Loaded makespan runs from earliest released worker to latest completed worker. Separate max-world-duration throughput reports release skew explicitly. Whole-rollout durations include both barrier waits. Final integrity checks and reporting are outside the 360-frame duration. Initial compilation is excluded from loaded timing; new loaded branches may still compile. This measures independent procedural rollout scheduling, not synchronous vector-policy throughput.",
    }
    benchmark.write_report(output, report)

    def progress(event):
        print(json.dumps(event, allow_nan=False), flush=True)

    report.update(supervise(options, args.envs, output.parent / f"{output.stem}-workers", on_event=progress))
    report["total_command_s"] = time.perf_counter() - started
    report["source_unchanged_during_run"] = source_manifest() == report["source_manifest"]
    if not report["source_unchanged_during_run"]:
        report.update(status="failed", physical_passed=False, error="Measured source changed during the run")
        report.pop("performance", None)
    benchmark.write_report(output, report)
    print(
        json.dumps({key: report.get(key) for key in ("status", "physical_passed", "performance", "error")}), flush=True
    )
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
