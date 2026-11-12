# Terminal measurements in evaluation reports

Native Isaac Lab resets completed worlds before returning their next observations.
Evaluation therefore copies small measurements from the accepted worker state
inside `SutureEnv._get_dones`, before selective reset, and carries them separately
in `extras["suturebot_terminal"]`. Only completed worlds receive entries, and the
mapping is replaced on every control step so earlier episodes cannot leak into
later results. This reporting does not alter task decisions, actions, rewards,
or reset behavior.

Each first-episode result now includes `terminal_evidence`: the online extraction
clearance lower bound, linear speed in m/s, angular speed in rad/s, engaged track
length in meters, and interaction status. `terminal_state` records the accepted
needle pose, commanded target pose, world velocity, physical time, and failure
reason. Poses contain position in meters followed by quaternion xyzw; velocity
contains three linear components followed by three angular components. Arrays
are detached JSON lists. Unavailable or nonfinite measurements are `null`;
nonfinite pose/velocity vectors are represented by a whole-vector `null`.

The clearance value is the task's existing online conservative bound at the
terminal accepted state. This reporting does not archive the tissue mesh or
independently recompute capsule clearance against a saved terminal mesh. It also
does not add an angular-speed or dwell-time success criterion. Earlier evaluation
JSON files without these fields cannot recover the missing terminal measurements
from their returned reset observations; a new evaluation is needed.

CPU regression tests exercise the actual environment selective-reset hook with
mock workers, mutate the source arrays and diagnostics during reset, and confirm
that terminal values remain unchanged while active worlds retain their state.
These tests verify reporting semantics, not physical task success.

## Interrupted evaluations

A `KeyboardInterrupt` during the active evaluation loop now saves the JSON report
and requested numerical trace before exiting with status 130. Completed first
episodes keep their original success, failure, timeout, and terminal measurements.
Unfinished worlds remain `null`; `episodes_unknown`, `unknown_env_ids`, and
`interruption_reason` make that uncertainty explicit. Overall `success_rate` is
`null` whenever any first episode is unknown. `observed_successes` and
`completed_episode_success_fraction` describe only the outcomes actually returned,
and must not be interpreted as the success rate of the full interrupted run.

The report and trace retain the same fully committed vector-step prefix. If interruption occurs
inside `env.step`, its pending pre-action sample is discarded: some workers may
have advanced, but no complete vector result is available. The report records
`control_steps_completed` and `discarded_pending_trace_step`. If interruption
arrives during the bookkeeping after a step returns, the entire uncommitted
step is conservatively removed from both the trace and episode results;
`discarded_uncommitted_trace_steps` records how many appended rows were removed.
The retained trace's completion mask is recomputed from its retained outcomes.
An interruption
before the first returned step writes a metadata-only NPZ with zero steps and no
fabricated transition arrays. Normal complete evaluations keep their existing
success-rate denominator and trace conventions.

An active video is finalized with an `INTERRUPTED` result slate and `INCOMPLETE`
labels for unknown worlds when the encoder remains usable. If it cannot be
finalized, the report records `video.published: false` and the reason; numerical
evidence still saves. A sampled pre-action video frame can exist for the pending
step and is not evidence that its action completed. Setup/preflight errors and
non-interruption runtime errors still propagate normally. Forced termination
(`SIGKILL`) cannot run this cleanup or save partial artifacts.

Run the CPU reporting checks with:

```bash
.venv/bin/pytest -q tests/test_evaluate.py tests/test_evaluation_trace.py \
  tests/test_evaluation_video.py tests/test_evaluation_interruption.py
```

The interruption tests use mocked worker boundaries with the real evaluator and
NPZ writer, and a short real FFmpeg encode. They cover a saved accepted prefix,
an interruption on the first step, retained terminal flags, unknown outcomes,
normal completion, and encoder cleanup; they do not establish physical success.

## Observed native interruption probe

A real eight-world model100 extraction evaluation under source `928478e`
persisted its [partial report](validation/extract_stereo_replay100_interrupt_probe.json),
[559-step trace](validation/extract_stereo_replay100_interrupt_probe.npz) and
[interrupted video](media/extract_stereo_replay100_interrupt_probe.mp4) before
environment cleanup. GNU timeout sent `INT` after 180 seconds with a 30-second
kill grace; the wrapper returned 124 after 190.543 seconds. The final report's
177.200-second timer excludes subsequent cleanup and launcher overhead.

The [CPU audit](validation/extract_stereo_replay100_interrupt_probe_audit.json)
verifies 4,472 accepted world transitions, one known task failure in world 4
at step 559, zero observed successes and seven unknown first-episode outcomes.
Overall `success_rate` remains `null`. The pending step was discarded; no
already-appended uncommitted row needed removal. Embedded trace metadata is
the earlier 176.659-second report snapshot; final JSON additionally records
the finished video and later timer. Their committed prefix and outcomes match.

The accepted terminal state reports `Regional FEM inverted an element: minimum
J=-0.0076564`; this is a reported solver failure, not an established initiating
cause. Entry and exit had been accepted, but 5.881 mm of track remained engaged
and the extraction-clearance bound was unavailable. No terminal mesh was
archived or independently reconstructed. The [inspected final slate](media/extract_stereo_replay100_interrupt_probe_slate.png)
correctly labels the run `INTERRUPTED`, world 4 `FAILURE` and seven worlds
`INCOMPLETE`. The [hash manifest](validation/extract_stereo_replay100_interrupt_probe_artifacts.json)
binds all raw artifacts and the audit source. This validates interruption
reporting and shutdown behavior; **full stereo extraction remains unverified**.
