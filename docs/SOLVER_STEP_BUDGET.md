# Proposed deterministic physical-step budget

**Design only: unimplemented.** No accepted-substep limit, timestep change,
convergence relaxation, or wall-clock episode cutoff has been added. Eight
physical scenes remain the default. A solver change requires evidence that
adaptive physical stepping caused the observed delay; a blocked native call,
CUDA graph destruction, or episode reset would need a different correction.

## Evidence and its limits

The existing PPO exit training log, `outputs/exit_teacher_feedback_train.log`,
records iteration 24 collecting 32 vector steps across eight worlds in
**298.093 seconds**; learning took 0.056 seconds. The adjacent collection times
were 11.758 and 8.912 seconds. This demonstrates a slow rollout batch, not a
298-second individual physical step. RSL-RL 5.5.1's
`rsl_rl/runners/on_policy_runner.py::learn` times policy sampling, `env.step`,
observation transfers/checks, and rollout bookkeeping together. Automatic
episode resets inside `env.step` are included. The logged failure metrics in
that batch do not identify the operation responsible for the delay.

The subsequent deterministic evaluation of
`logs/exit_teacher_feedback/model_25.pt` succeeded in **8/8 episodes**, at
230–231 control steps, with no physical failures or timeouts. Its
`outputs/exit_teacher_25.json` reports **74.601333672 seconds** from before
simulation launch through cleanup; the enclosing command took approximately
79 seconds. The configured 120-second periodic stack dumper did not fire during
this shorter evaluation. This result does not reproduce or explain the slow
stochastic training batch.

The [certified reference extraction report](validation/reference_extraction_certified.json)
provides a healthy contact baseline. Every one of eight scenes completed all
840 control frames with exactly **3,360 accepted physical substeps**, **zero
refinements**, and a minimum timestep of **1/240 second**. Physical duration was
14 seconds. Maximum coupling iterations per scene were
`[33, 33, 39, 39, 46, 40, 43, 28]`. Thus this particular complete insertion and
extraction used four accepted substeps in every frame. It is geometric reference
control, not learned extraction, and does not bound work for arbitrary actions.

Both reports use solver fingerprint
`d115d9751a6f03688c04a614b22cdee2a5918d16a7d8cb50a7c8e804b71e8ca4`.
Evidence file SHA-256 values are:

| File | SHA-256 |
| --- | --- |
| `outputs/exit_teacher_25.json` | `c5e1398b99b7bf37e70dd8b0f2523953b3b2b13b394cfc0a0b1553804c0058e0` |
| `docs/validation/reference_extraction_certified.json` | `d95d7e9d8d53f64edd51ca8d2a28815ae3daa6a0daeb875ae6e30c4ac71b6124` |

## Where work can accumulate

Source paths below are relative to the
`third_party/newton-solver-suturebot` submodule:

| Source | Relevant behavior |
| --- | --- |
| `src/newton_solver_suturebot/examples/example_fem_needle_insertion.py::Example.simulate` | Advances a frame by accepted intervals; retries rejected intervals at half the timestep. No accepted-substep cap exists. |
| Same file, `Example.start` | Constructs the needle/tissue coupler with `max_iterations=160`. |
| Same file, `Example._fail`, `step`, and `report` | Stops the scene, reports physical failure, and exposes accepted time and counters. |
| `src/newton_solver_suturebot/_src/coupling.py::NeedleTissueCoupler.step` | Commits only converged, motion-resolved trials. On rejection restores native MuJoCo state, FEM warm start, trial forces, and uncommitted ALM state. |
| `src/newton_solver_suturebot/parallel.py::_worker` | Applies the held target increment, calls the example's `step`, then returns its accepted state and diagnostics. |

For the current four-substep, 60 Hz configuration, normal `sim_dt` is 1/240 s.
`minimum_retry_dt = min(sim_dt / 256, 5e-6)` equals 5 microseconds. A rejection
above that floor can halve the timestep once more, to
`(1/240) / 1024 = 4.0690104` microseconds. If those tiny intervals succeed but
never satisfy recovery's two consecutive `coupler.iterations <= 4` condition,
one control frame can require **4,096 accepted intervals**. Rejection at or
below the retry floor fails instead of halving again. The final interval is
clamped to remaining frame time.

Each coupler solve has its existing 160-iteration limit. Rejected attempts and
device-graph-to-host fallback can add work, so `4096 * 160` is an illustration
of the scale, not an exact global upper bound on evaluations or wall time.
Reducing the iteration limit, increasing the retry floor, or weakening
convergence/motion tolerances is not part of this proposal.

## Conditional implementation

If repeated slow-worker stack samples and counters identify accepted-step
refinement as the cause, add an optional positive integer parser argument,
tentatively `--max-accepted-substeps-per-frame`. Its default would be `None`
(current unlimited-per-frame behavior). This flag does **not** exist yet.
Choose an opt-in training value from observed healthy and adverse rollouts;
64 or 128 are candidates for measurement, not validated settings.

At frame entry, save the cumulative accepted-step count and physical time.
At the top of the remaining-time loop, before clearing forces, preparing the
drive, or calling the coupler, compare accepted steps since frame entry to the
configured limit. If the limit is reached while positive frame time remains:

1. Call `_fail` with an explicit budget-exhausted reason and the count, accepted
   physical duration, remaining duration, and next attempted timestep.
2. Break out of the frame loop and retain its existing tissue-integrity checks.
3. Return the last accepted needle/tissue state, native MuJoCo time, velocities,
   and interaction history. Do not advance unperformed time or change any pose.

An exactly completed frame at the limit must succeed: check only while time
remains, not unconditionally after incrementing the accepted-step counter.
Reset the local count every frame. A rejected trial consumes no *accepted-step*
budget; its existing bounded retry/failure mechanism remains in force. A
separate cumulative-trial budget would require a separate design and tests.

Add report fields for configured limit, accepted substeps in the last frame,
frame start time, accepted and remaining physical duration, and frame-complete
status. Initialize them on reset. Existing cumulative counters remain intact.
A budget stop is a failed physical episode with partial frame advancement, not
a successful or complete frame. The task's current `TaskProgress.update` already
makes `failure_reason`/`task_status == 'failed'` dominate apparent success.
Workers can return the accepted state normally and the environment can reset
that failed world through its ordinary episode lifecycle.

This bounds accepted work, not elapsed wall time. It cannot interrupt a hung
native/CUDA operation, repair graph destruction, or shorten a reset. The
existing `ParallelSutureScenes(timeout=600)` is a wall-clock receive timeout
that raises to the caller, not a deterministic physical failure mechanism.

## Diagnostics before implementation

The temporary diagnostic launcher registers `faulthandler` in parent and spawned
workers, with a periodic 120-second dump and an explicitly registered `SIGUSR1`
handler. A parent blocked in `Connection.recv` identifies only a waiting parent.
Obtain repeated samples from the worker concerned and distinguish
`Example.simulate`/coupling trials from `_reset_scene`/reconstruction/destruction.
A single stack snapshot inside a normal operation does not establish its cost.
Do not signal a process unless its diagnostic handler is known to be registered.

The optional [evaluation trace](../src/isaaclab_suturebot/evaluation_trace.py)
stores physical state and physical time **before** the action; rewards, terminal
flags and task metrics describe the resulting transition. It does not store
per-frame wall time, accepted-substep counts, or the full solver diagnostics.
`first_episode_mask` includes the terminal transition and excludes later reset
episodes. Physical-time deltas are meaningful only within the same reset count;
they cannot reconstruct the last accepted time on a transition that auto-resets.
This trace alone cannot attribute a slowdown to refinement. Worker execution
timestamps include action application, stepping, and observation/report copying;
their overlap proves concurrent activity, not simultaneous progress in one kernel.

## Tests and compatibility required before enabling a limit

Use the source CPU fixtures in `tests/test_needle_step_resolution.py` and
`tests/test_needle_insertion_example.py`: `_example`, `_prepare`, and a wrapped
real coupler can force a small accepted interval while retaining physical
integration. Existing tests already check rollback, native time, unchanged
tolerances, and recovery to a complete frame. Add regressions for:

- Disabled limit reproducing ordinary complete-frame behavior.
- Exactly `K` accepted intervals filling a frame without failure, including a
  subsequent frame to prove the counter is local.
- Exhaustion with remaining time: exactly `K` accepted commits, no next trial,
  unchanged last accepted arrays/native state/history, partial elapsed time,
  and an explicit failed diagnostic.
- Rejected attempts retaining transaction rollback and not being counted as
  accepted intervals; force and motion tolerances remain unchanged.
- Invalid limits rejected before simulation, reset clearing frame diagnostics,
  and task failure overriding otherwise successful event evidence.

`SutureSceneConfig.example_arguments` can already forward a new source parser
option and is included in the scaling gate's physical configuration. The native
task currently exposes no generic example-argument override, so enabling the
option in training would also require explicit environment/CLI plumbing and
checkpoint metadata. Any such source edit changes `solver_fingerprint`; rerun
the eight-scene scaling gate and keep the budget in physical runtime identity.
Do not silently validate old checkpoints against a changed budget or solver.
Unmodified historical reports remain evidence for their original workload.

The separate threaded demo's
`example_fem_needle_suture.py::Example.simulate` overrides this loop. A guard in
the insertion example alone would cover this project's physical worker backend,
not automatically the threaded demo. Wider support needs its own integration
and tests. Neither variant is changed by this document.
