"""CPU-only checks for independent scheduling, accounting and failure cleanup."""

from __future__ import annotations

import copy
import dataclasses
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import benchmark_independent_rollouts as independent
from scripts import benchmark_insertion as reference
from scripts.benchmark_independent_rollouts import Options, completion_checks, run_rollout, summarize, supervise


class FakeRuntime:
    """Cheap worker-owned feedback state; no physics or GPU imports."""

    def __init__(self, options, env_id):
        self.options, self.env_id = options, env_id
        self.pid = os.getpid()
        self.state = [env_id * 1000]
        self.metadata = {"config": {"frame_dt": 0.1}}
        self.closed = False

    def synchronize(self):
        pass

    def step(self, frame):
        if self.state[0] != self.env_id * 1000 + frame:
            raise AssertionError("Feedback state was not owned by this worker")
        if os.getpid() != self.pid:
            raise AssertionError("Runtime was constructed in a different process")
        self.state[0] += 1
        return {
            "frame": frame,
            "physical_delta_s": 0.1,
            "accepted_substeps": 4,
            "coupling_evaluations": frame + 1,
            "optimization_counter_deltas": {"launches": 3},
        }

    def finish(self):
        return {
            "physical_passed": self.state[0] == self.env_id * 1000 + self.options.frames,
            "final_state": self.state[0],
        }

    def close(self):
        self.closed = True


class FailingRuntime(FakeRuntime):
    def step(self, frame):
        if self.env_id == 1 and frame == 3:
            raise RuntimeError("deliberate physical failure")
        return super().step(frame)


class CrashingRuntime(FakeRuntime):
    def step(self, frame):
        if self.env_id == 1 and frame == 3:
            os._exit(7)
        return super().step(frame)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class RecordingBarrier:
    def __init__(self, clock, runtime, delay):
        self.clock, self.runtime, self.delay = clock, runtime, delay
        self.frames = []

    def wait(self, timeout):
        self.frames.append(self.runtime.state[0])
        self.clock.now += self.delay


class TimedRuntime(FakeRuntime):
    def __init__(self, options, clock):
        super().__init__(options, 0)
        self.clock = clock

    def step(self, frame):
        self.clock.now += frame + 1
        return super().step(frame)

    def finish(self):
        self.clock.now += 5
        return super().finish()


def options():
    return Options(frames=8, capture_start=2, capture_stop=6, timeout_s=10)


def world(env_id, start, finish):
    rows = [
        {
            "frame": frame,
            "physical_delta_s": 0.1,
            "accepted_substeps": 4,
            "coupling_evaluations": frame + 1,
            "optimization_counter_deltas": {"launches": 3},
        }
        for frame in range(8)
    ]
    return {
        "env_id": env_id,
        "pid": 100 + env_id,
        "physical_passed": True,
        "metadata": {"config": {"frame_dt": 0.1}},
        "rows": rows,
        "loaded_started_s": start,
        "loaded_finished_s": finish,
        "whole_started_s": 0.0,
        "whole_finished_s": finish + 10,
    }


class IndependentRolloutTests(unittest.TestCase):
    def test_spawn_import_sets_worker_thread_budget_before_numpy(self):
        command = [
            sys.executable,
            "-c",
            "from scripts import benchmark_independent_rollouts; import os; "
            "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'])",
        ]
        result = subprocess.run(
            command,
            cwd=independent.ROOT,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "9", "OMP_NUM_THREADS": "9"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "1 1")

    def test_default_workload_matches_existing_insertion_benchmark(self):
        original = reference.parser().parse_args(["--output", "unused.json"])
        current = independent.parser().parse_args(["--output", "unused.json"])
        settings = Options()
        self.assertEqual(
            (current.envs, current.device, current.substeps), (original.envs, original.device, original.substeps)
        )
        self.assertEqual(
            (settings.frames, settings.capture_start, settings.capture_stop),
            (original.frames, original.capture_start, original.capture_stop),
        )
        self.assertTrue(settings.include_tissue)
        self.assertFalse(current.compact_observations)
        self.assertEqual(current.example_argument, original.example_argument)

    def test_final_physical_checks_require_events_held_arc_and_all_observation_fields(self):
        observation = {
            "diagnostics": {"entry_count": 1, "exit_count": 1, "failure_reason": None, "physical_time_s": 6.0},
            "needle_pose": [0, 0, 0, 0, 0, 0, 1],
            "needle_velocity": [0] * 6,
            "thread_positions": [[0, 0, 0], [0.1, 0, 0]],
            "gripper_target_pose": [0, 0, 0, 0, 0, 0, 1],
        }
        controller = {"commanded_arc_complete": True, "phase": "holding"}

        def check(obs, state):
            return completion_checks(obs, state, initial_time=0, expected_duration=6)

        self.assertTrue(all(check(observation, controller).values()))
        mutations = (
            lambda obs, state: obs.pop("thread_positions"),
            lambda obs, state: obs.update(thread_positions=[[float("nan"), 0, 0]]),
            lambda obs, state: obs["diagnostics"].update(entry_count=0),
            lambda obs, state: obs["diagnostics"].update(exit_count=0),
            lambda obs, state: obs["diagnostics"].update(physical_time_s=5.9),
            lambda obs, state: obs["diagnostics"].update(failure_reason="failed"),
            lambda obs, state: state.update(commanded_arc_complete=False),
            lambda obs, state: state.update(phase="grasp_lost"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                obs, state = copy.deepcopy(observation), dict(controller)
                mutate(obs, state)
                self.assertFalse(all(check(obs, state).values()))

    def test_import_provenance_requires_the_hashed_checkout(self):
        relative = "third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/_grasp_procedure.py"
        expected = independent.ROOT / relative
        with patch.object(independent.inspect, "getfile", return_value=str(expected)):
            independent.require_checkout_source(object(), relative)
        with patch.object(independent.inspect, "getfile", return_value=str(Path("/different-checkout") / relative)):
            with self.assertRaisesRegex(RuntimeError, "editable"):
                independent.require_checkout_source(object(), relative)

    def test_shared_procedure_provenance_resolves_the_bundled_solver_checkout(self):
        from isaaclab_suturebot.procedural import ProceduralGraspController

        independent.require_checkout_source(
            ProceduralGraspController,
            "third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/_grasp_procedure.py",
        )

    def test_only_two_barriers_and_loaded_timing_excludes_waits(self):
        settings = options()
        clock = Clock()
        runtime = TimedRuntime(settings, clock)
        start = RecordingBarrier(clock, runtime, 100)
        end = RecordingBarrier(clock, runtime, 200)
        events = []
        result = run_rollout(runtime, settings, start, end, lambda kind, value: events.append(kind), clock)
        self.assertEqual(start.frames, [2])
        self.assertEqual(end.frames, [6])
        self.assertEqual(events, ["loaded_ready", "loaded_complete"])
        self.assertEqual(result["loaded_finished_s"] - result["loaded_started_s"], 3 + 4 + 5 + 6)
        self.assertEqual(result["start_barrier_wait_s"], 100)
        self.assertEqual(result["end_barrier_wait_s"], 200)
        self.assertEqual(result["whole_finished_s"] - result["whole_started_s"], sum(range(1, 9)) + 300)
        self.assertEqual(result["final_validation_s"], 5)

    def test_makespan_uses_total_completed_work_not_sum_of_world_times(self):
        result = summarize([world(0, 10, 14), world(1, 10.2, 15)], options(), 2)
        loaded = result["loaded"]
        self.assertEqual(loaded["completed_world_steps"], 8)
        self.assertEqual(loaded["wall_makespan_s"], 5)
        self.assertEqual(loaded["env_steps_per_s"], 8 / 5)
        self.assertAlmostEqual(loaded["max_world_duration_s"], 4.8)
        self.assertAlmostEqual(loaded["env_steps_per_s_from_max_world_duration"], 8 / 4.8)
        self.assertAlmostEqual(loaded["world_duration_s"]["p50"], 4.4)
        self.assertAlmostEqual(loaded["world_duration_s"]["p95"], 4.76)
        self.assertEqual(loaded["accepted_substeps"], 32)
        self.assertEqual(loaded["coupling_evaluations"], 2 * (3 + 4 + 5 + 6))
        self.assertEqual(loaded["optimization_counter_deltas"]["launches"], 24)

    def test_invalid_work_never_reports_throughput(self):
        mutations = (
            lambda data: data.pop(),
            lambda data: data[1].update(env_id=0),
            lambda data: data[1].update(pid=data[0]["pid"]),
            lambda data: data[1].update(physical_passed=False),
            lambda data: data[1]["rows"].pop(),
            lambda data: data[1]["rows"][3].update(frame=2),
            lambda data: data[1]["rows"][3].update(physical_delta_s=0),
            lambda data: data[1]["rows"][3].update(physical_delta_s=float("nan")),
            lambda data: data[1].update(loaded_finished_s=float("nan")),
            lambda data: data[1]["metadata"]["config"].update(frame_dt=0.09),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                data = copy.deepcopy([world(0, 10, 14), world(1, 10.2, 15)])
                mutate(data)
                with self.assertRaises(ValueError):
                    summarize(data, options(), 2)

    def test_spawned_workers_own_separate_feedback_state(self):
        report = supervise(options(), 3, None, runtime_factory=FakeRuntime)
        self.assertEqual(report["status"], "complete", report["error"])
        self.assertEqual([value["final_state"] for value in report["worlds"]], [8, 1008, 2008])
        self.assertEqual(len({value["pid"] for value in report["worlds"]}), 3)
        self.assertNotIn(os.getpid(), {value["pid"] for value in report["worlds"]})
        self.assertEqual(report["performance"]["loaded"]["completed_world_steps"], 12)
        for kind in ("loaded_ready", "loaded_complete"):
            self.assertEqual(sum(value["kind"] == kind for value in report["events"]), 3)
        self.assertEqual(set(report["worker_exit_codes"].values()), {0})

    def test_worker_failure_aborts_peers_and_does_not_publish_throughput(self):
        started = time.monotonic()
        report = supervise(options(), 2, None, runtime_factory=FailingRuntime)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["physical_passed"])
        self.assertNotIn("performance", report)
        self.assertIn("deliberate physical failure", report["error"])
        self.assertTrue(all(value is not None for value in report["worker_exit_codes"].values()))

    def test_abrupt_worker_exit_is_detected_without_waiting_for_barrier_timeout(self):
        started = time.monotonic()
        report = supervise(options(), 2, None, runtime_factory=CrashingRuntime)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(report["status"], "failed")
        self.assertNotIn("performance", report)
        self.assertIn("exited", report["error"])
        self.assertEqual(report["worker_exit_codes"]["1"], 7)

    def test_invalid_configuration_rejected(self):
        for change in ({"capture_stop": 9}, {"capture_start": 6}, {"substeps": 0}, {"timeout_s": float("nan")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                dataclasses.replace(options(), **change)


if __name__ == "__main__":
    unittest.main()
