# Parallel simulation performance

Eight independent physical scenes passed the scaling gate before curriculum work
started. Each scene contains the authored wound tissue crop (7,205 particles and
29,160 tetrahedra), a dynamic curved needle, finite force Cartesian control, and
the source solver's contact, puncture, and friction mechanics. Four physical
substeps per 60 Hz action, the default nonlinear iteration budgets, and all
convergence tolerances are retained. The benchmark does not include thread or an
articulated robot.

Eight scenes remain the training default. A controlled contact comparison
measured **55.92 environment steps/s with eight scenes versus 39.95 with
sixteen** under MPS. Eight was about 40% faster in aggregate for this workload;
sixteen-scene physical reset timing remains unmeasured. This is a measured
choice between these two configurations, not an exhaustive optimum.

Measurements on the NVIDIA GB10 with CUDA 13, 12 November 2026:

| Workload | Scenes | Aggregate scene steps/second |
| --- | ---: | ---: |
| Reference insertion, separate CUDA contexts | 1 | 18.98 |
| Reference insertion, separate CUDA contexts | 8 | 21.06 |
| Reference insertion, CUDA MPS | 8 | 55.91 |

The contact workload runs 340 actions per scene, or 5.67 seconds of physical
time, driving the needle through the two wound lips at 3 mm/s with the original
smooth acceleration ramp. Throughput measures calls to `step`, including full
tissue observation copies, and excludes startup and resets. All eight scenes
recorded physical entry and exit events, remained finite, and had no failed
physical steps. Needle shaft extraction is not established by this workload:
the reference ends after the tip exits.

MPS improved this measurement by 2.65 times relative to the earlier eight-context
run. An unrelated GPU example overlapped part of that earlier run, so the ratio
is indicative rather than a controlled hardware speedup. These are simulator
measurements, not policy learning throughput. Rendering, policy updates, episode
resets, and workload phase affect training speed. The earlier approach-only
scaling gate was faster because the needle had not entered tissue.

The raw [single-scene](validation/contact_1_initial.json),
[eight-scene](validation/contact_8_initial.json), and
[eight-scene MPS](validation/contact_8_mps.json) reports include per-frame timings
and physical diagnostics. The [MPS control log](validation/contact_8_mps_control.json)
records the private daemon, eight active scene contexts, and successful shutdown.
MPS preserves the physical model and solver settings. Floating point summation
order can change: runs were physically consistent, but were not bitwise identical.

## Sixteen-scene trial

A separate [sixteen-scene scaling gate](validation/scaling16.json) passed all
checks with the unchanged physical model: sixteen distinct worker processes,
overlapping worker execution intervals on every measured step, finite states,
positive tetrahedral volumes, fixed boundaries, independent action responses,
and selective reset isolation. It measured 161.71 aggregate environment steps
per second, or 10.107 vector steps per second, during 120 free-space steps after
eight warmup steps. Startup took 17.72 seconds. This proves sixteen concurrent
scenes for that workload; it does not establish the same throughput in contact.

The subsequent 340-step contact trial reached the selected-scene reset timing
block before its 160-second time limit interrupted it. At the last printed
sample, zero-based frame 320, all sixteen scenes were outside tissue with three
entries, three exits, and no reported physical failure. That version of the
script wrote its JSON only after resets, so the full per-frame timings, final validation flags,
and reset results were lost. The [raw log](validation/contact16_incomplete.log)
and [explicitly incomplete diagnostic](validation/contact16_incomplete.json)
are retained as historical evidence; that interrupted trial supplies no
completed contact-throughput or reset result.
A concurrent CPU fitting job was permitted, so this was also not an isolated
CPU performance comparison. The two bounded commands took about 202 seconds
including startup and cleanup. Eight scenes remain the training default.

Fresh sequential eight- and sixteen-scene runs then completed the same 340-frame
contact workload with the frozen target code, identical physical configuration,
MPS, and no other GPU job. Both passed finite-state, entry/exit and failure-free
checks. Every scene recorded three physical entries and exits and exactly 1,360
accepted substeps, with no refinement. Neither run requested reset timing.

| Completed contact run | Startup (s) | Measured stepping (s) | Aggregate scene steps/s | Mean vector-step latency (s) |
| --- | ---: | ---: | ---: | ---: |
| [Eight scenes](validation/contact8_controlled.json) | 13.743 | 48.639 | **55.922** | 0.1431 |
| [Sixteen scenes](validation/contact16_complete.json) | 18.164 | 136.160 | **39.953** | 0.4005 |

Eight scenes delivered 1.400 times the aggregate contact throughput; sixteen
increased vector-step latency by 2.799 times. This favors the existing
eight-scene default for contact training despite the faster sixteen-scene
free-space gate. It does not establish learned-policy throughput or an optimal
world count for every workload. There was one complete run per count, without
rendering, policy updates or reset tests; startup is reported separately and
shutdown is excluded. The sixteen-scene contact-reset cost remains unknown.
The [comparison and artifact hashes](validation/contact_8_vs_16_comparison.json)
bind both raw reports, execution logs and the benchmark source snapshot.

The original `outputs/scaling.json` is unchanged. The new gate is
`outputs/scaling16.json`; a future sixteen-scene training run would need to
select it explicitly with `--gate outputs/scaling16.json`. No contact or solver
tolerance was relaxed for this trial.

## Use MPS

The optional launcher starts a daemon in a fresh private temporary directory,
runs the command and its workers, and shuts down only that daemon:

```bash
uv sync --locked --extra isaaclab
scripts/with_mps.sh .venv/bin/suturebot-scale --num-envs 8 --steps 120
scripts/with_mps.sh .venv/bin/suturebot-train \
  --mode teacher --stage approach --num-envs 8 --iterations 128 --output logs/new_approach_teacher_mps
```

It requires Linux with `nvidia-cuda-mps-control`, `setsid`, `timeout`, and GNU `env` on the
path, and an MPS-compatible NVIDIA device. Existing `CUDA_VISIBLE_DEVICES` is
respected. It does not change the GPU compute mode or contact another daemon.
It sets BLAS/OpenMP thread counts to one before Python starts; override this with
`SUTUREBOT_CPU_THREADS` if measurements support a different value. Ctrl-C/SIGINT
is first forwarded to the command parent, leaving workers and the encoder running
while it saves artifacts and closes them. The default grace is ten seconds;
`SUTUREBOT_INTERRUPT_GRACE_SECONDS` accepts an integer from 1 to 120. After that
bounded opportunity, any remaining owned process group receives TERM, followed
by KILL if necessary after another five seconds. TERM/HUP are forwarded to the
owned group directly. Only the private daemon is stopped, after process cleanup.
Normal command exit status is preserved; an interrupted wrapper exits 130.
Private logs remain at the printed temporary path for diagnosis.
The launcher resets inherited signal dispositions before starting Python, so
SIGINT also interrupts the command directly rather than waiting for cleanup.

For bounded evaluations that should preserve partial results, use
`timeout --signal=INT --kill-after=30s DURATION scripts/with_mps.sh ...`.
GNU `timeout` normally returns 124 after reaching its duration even when the
child saves a report and exits 130. Default TERM does not request Python's
`KeyboardInterrupt` reporting path. Increase the outer kill allowance if a
longer launcher grace is configured. This is a bounded cleanup opportunity,
not a guarantee that an unresponsive native operation will return.

Launch interruptible runs with a direct virtual-environment executable, such as
`.venv/bin/python -m isaaclab_suturebot.evaluate`. The installed `uv run` does not
forward a parent-only SIGINT to its Python child, so place environment setup
outside this launcher. Historical experiment commands remain recorded as
executed; they do not establish graceful interruption through `uv run`.

The earlier two-second grace was reproduced dropping a real Python handler's
three-second artifact save. CPU subprocess tests now verify that save through
both direct SIGINT and GNU timeout, preserve worker operation during the first
interrupt, and forcibly clean a parent/worker pair that ignores graceful signals.
Interrupted evaluation also saves its numerical evidence before potentially slow
worker cleanup; see [terminal reporting](TERMINAL_EVIDENCE.md#interrupted-evaluations).
The [CPU interrupt diagnostic](validation/mps_interrupt_cpu.json) is reproduced
with `.venv/bin/python scripts/check_mps_interrupt.py --output outputs/mps_interrupt_cpu.json`.
It substitutes a private stub for MPS control and runs no GPU work. It records
the exact launcher/script hashes, interpreter and uv version, and each real
process's observed artifact-save/exit behavior.

The physics workers retain separate processes, model state, contact histories,
and reset ownership. MPS allows their CUDA work to share the device efficiently.
A native Isaac Lab training process also has its own CUDA context for rendering
and policy computation.

To reproduce the contact workload and reset checks:

```bash
scripts/with_mps.sh .venv/bin/python scripts/benchmark_contact.py \
  --envs 8 --frames 340 --reset-timing --output logs/contact_8_mps.json
```

The benchmark now atomically checkpoints its versioned JSON report immediately
after physical stepping, before any reset call. It then checkpoints every
validated selected reset, the all-scene reset, and final cleanup. The physical
measurements and per-frame timings therefore survive an interrupted reset test.
An atomic replacement prevents a partial write from corrupting the previous
checkpoint; nonfinite failure metadata is represented as JSON `null`.

Inspect completion fields before interpreting a result:

- `physical_complete` says all requested frames ran. `physical_passed` also
  requires finite state, entry and exit in every scene, and no physical failure.
- `reset.requested` distinguishes an omitted reset test. `reset.completed` is
  true only after all three selected resets, neighbor isolation, and the
  all-scene reset have been validated. The selected trial count and timing list
  show partial progress; unverified checks and timings remain `null`.
- `status=complete` and `phase=finished` require successful physical validation
  and completed cleanup. A caught interruption records `status=interrupted`
  with its active phase. A hard termination can leave `status=running`; its
  saved physics data remains usable, but later phases are not established.

Exact reset comparisons cover observed needle pose, commanded target pose,
needle velocity, tissue positions, and tissue velocities. Entry/exit counts and
physical time must return to zero; reported failure reason and interaction
status, when present, must match initialization. Neighbor checks compare those
same observed arrays plus their diagnostics and event histories. These checks
do not establish equality of every hidden nonlinear-solver buffer; the report
records this observation scope explicitly.

The CLI returns a nonzero status for failed physical validation and propagates
interruptions. The old incomplete sixteen-scene artifact above cannot be
recovered by this reporting change. The new completed comparison is a separate
measurement and does not retroactively complete its reset tests.

## Reset cost and remaining bottlenecks

After contact, resetting one selected scene took 1.91–2.07 seconds under MPS;
resetting all eight concurrently took 2.32 seconds. The selected scene's tissue
and needle exactly matched its initial state, and other scenes' state and
contact history were unchanged. Reset currently rebuilds the selected source
scene to clear all nonlinear solver and contact history reliably. Frequent
short-episode resets can dominate training time.

A single-scene profile found 45,782 device-to-host array conversions over 1,360
physical substeps. Those calls accounted for about 12 seconds of a 22-second
profiled run, including waits for solver and rigid-state synchronization. Full
observation copying itself was small (about 0.05 seconds). Compact observations
are available through `include_tissue=False`, but retaining nonlinear solver
state on the device and reducing synchronization is the larger future opportunity.
The installed Warp stream context changes device-global state, so sharing these
solvers across Python threads was not used as a concurrency shortcut.

The source solver commit `79fb7e3c642d4aefc1ae11b68994c2bd99d12e0f` passed the
required CUDA suite: 612 tests, including the new parallel isolation/reset tests,
with five existing expected failures. Source lint and formatting checks passed.

## Extraction reference and reward

The extraction reference continues to `plan.finish_angle + needle_span`, using
the source stitch planner's clearance for the needle tail. With the default
geometry and 3 mm/s speed, the reference reaches that pose after approximately
11.80 seconds. Allow 14 seconds for evaluation and settling:

```bash
scripts/with_mps.sh .venv/bin/suturebot-evaluate \
  --controller reference --stage extract --episode-seconds 14 \
  --output outputs/reference_extract.json
```

This command evaluates physical reachability; it is not a trained policy. The
340-frame contact report above ends earlier and does not establish extraction.

After an accepted exit at the material goal, extraction shaping rewards reduced
shaft engagement and actual needle pose progress toward the clear endpoint.
Engaged length, pose error, and the previous target potential are anchored once
at that transition. Repeated exit events cannot reset those baselines. This phase
has no positive reward for standing still; its progress shaping uses the PPO
discount of 0.995, so forward/backward cycles cannot accumulate discounted
progress rewards. Approach, insertion, and exit shaping are unchanged. Success
requires accepted entry/exit evidence, outside status, negligible engaged length,
low actual velocity, and a strictly positive conservative clearance bound for the
entire capsule chain against the whole deformed pad. The bound includes inactive
tissue, needle radius, rigid pose error, and active tissue deformation. See
[the extraction certificate](EXTRACTION_CLEARANCE.md) for its proof and limits.

## Reproduce the whole-shaft clearance check

The 840-step, eight-scene physical reference completed extraction in all scenes.
At its final accepted state, the conservative capsule-to-deformed-pad clearance
bound exceeded 0.867 mm, every track had zero engagement, fixed particles matched
their initial state exactly, and the minimum tetrahedral volume ratio exceeded
0.999985. This validates the final state of the geometric reference, not a learned
policy or clearance at every earlier time. See the archived
[clearance result](validation/reference_extraction_clearance.json).

That historical report's `first_success_step=672` used the earlier status/track
criterion and does **not** establish whole-shaft clearance at step 672. A later
CPU check found a negative rest-pad capsule bound at that pose. The certificate
above applies to the saved final state at step 840. The current online guard
rejects step 672 and certifies the actual saved final state in all eight scenes;
the archived intermediate tissue state is insufficient to recover its exact
first certified success time retrospectively.

A fresh run with the strict online guard completed **8/8 scenes**, first
succeeding at step 700 (11.6667 s) with an online lower bound of 0.03211 mm in
each scene. At the saved final step 840, every scene had zero engagement,
unchanged fixed nodes, and a direct whole-capsule clearance bound of at least
0.867072 mm. The minimum tetrahedral volume ratio was 0.999984974. The CPU checker
verified the new archive's SHA256 and embedded metadata against its report.
See the [new physical trace](validation/reference_extraction_certified.json),
[clearance certificate](validation/reference_extraction_certified_clearance.json),
and [stereo video](media/reference_extraction_certified.mp4). These establish
reference reachability, not learned-policy extraction.

The run simulated 14 seconds in 118.83 seconds including worker startup,
rendering, and video encoding: approximately 56.55 aggregate environment steps
per wall second. Its 421-frame video includes the initial state and plays at
30 fps, so the encoded duration is 14.033 seconds. The saved state remains in
`outputs/reference/extraction_certified.final_state.npz`; the
[artifact manifest](validation/extraction_certified_artifacts.json) records its
hash alongside the tracked reports, video, preview, and task implementation.

Record a new video and preserve its actual final state with:

```bash
scripts/with_mps.sh .venv/bin/python scripts/record_reference.py \
  --stage extract --frames 840 --num-envs 8 --save-final-state \
  --output outputs/reference/new_extraction.mp4
```

The flag adds `new_extraction.final_state.npz`; the default recording outputs and
camera settings are unchanged. The archive stores accepted needle/tissue state,
reference geometry, fixed-particle indices, and physical-run metadata. The JSON
report records its SHA256. No pickled Python objects are required.

Check that archive without starting CUDA or the simulator:

```bash
OPENBLAS_NUM_THREADS=1 uv run --locked python scripts/check_reference_clearance.py \
  --state outputs/reference/new_extraction.final_state.npz \
  --report outputs/reference/new_extraction.json \
  --output outputs/reference/new_extraction.clearance.json
```

The checker reconstructs the entire pad using the final active tissue positions
and the unchanged inactive regions. It verifies a closed, consistently oriented
surface and tests the full authored needle capsule chain. Exact point-to-triangle
distances at polyline samples give a conservative continuous clearance bound
after subtracting the capsule radius, half the maximum sample gap, a raw
quaternion normalization allowance, and a 1 nm numerical margin. A winding-number test distinguishes an outside needle from one
fully embedded inside tissue. Positive tetrahedral volumes, finite state, exact
fixed positions, physical completion evidence, and shaft release are also required.
Exit status is zero only when every scene passes; failed checks return one and
malformed/mismatched archives return two.

To recheck the first recorded extraction, use `extraction.final_state.npz` and
`extraction.json` with a new output such as `extraction.clearance.rechecked.json`.
That archive predates the official save option: its final poses must match the
report's final trace exactly, and the certificate explicitly records that no
original full-state file hash was available. New recordings use the stronger
metadata and SHA256 checks.
