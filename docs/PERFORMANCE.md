# Parallel simulation and benchmarking

Optimize for **aggregate environment steps per second** when collecting many
parallel simulations. Keep per-scene latency and memory as secondary measures;
a faster single scene does not establish better batch throughput.

Use eight physical scenes as the starting configuration. Every scene owns a
worker process, rigid-body state, FEM tissue, ANCF thread and contact history.
CUDA MPS can share GPU execution among those processes. Throughput depends on
contact, rendering, resets and policy updates; measure the workload you intend
to train instead of inferring training speed from a short physics check.

## Current standalone optimization measurements

The optional analytic contact response is installed in both solver checkouts.
**60 FPS has not been reached.** On the GB10, the final public on/off comparison
measured **12.030 → 13.688 FPS during loaded insertion**. Eight MPS scenes measured
**38.362 → 42.496 aggregate insertion steps/s**, or **4.795 → 5.312 FPS per scene**.
These are one pair each; the earlier private eight-scene pair gained only 1.7%,
so the observed gains are not a universal speedup claim.

Run the faster measured option from the standalone solver checkout:

```bash
./docker/run.sh fem_needle_grasp --analytic-contact-newton --lift-height 0
```

The viewer now includes an inspection lift; `--lift-height 0` preserves the
insertion-only workload used by the measurements below.

It remains off by default. The actual installed CUDA suite passed 1,087 tests in
209.972 seconds (three skips and five expected failures), with all 8,969 source
and asset hashes unchanged. The ordinary Docker command also passed the complete
360-frame physical insertion test. No Docker rebuild is required with the
current source-mounted image.

The final public-option Nsight capture covers all 41 late-insertion frames
219–259: **649,522 kernels, 625,909 of them graph nodes (96.4%)**. Physics wall
union is **5.710 s**, with **2.654 s** of traced CUDA activity (46.5% activity
coverage, not SM utilization). **1,517 native trial batches produced 164 accepted
intervals**, with no adaptive refinement. Actual copies occupied 48.1 ms in
worker command ranges. The main remaining cost is repeated nonlinear coupling
and its dependent GPU results; drawing is excluded. The largest individual
kernel family is the fused Chebyshev recurrence at 307 ms summed. The
[final Nsight report](../third_party/newton-solver-suturebot/nsys/results/fem_needle_grasp-2026-11-13-renewed/final-capture.nsys-rep)
and [interactive breakdown](../third_party/newton-solver-suturebot/nsys/results/fem_needle_grasp-2026-11-13-renewed/index.html)
retain trace-quality evidence and raw timing hashes. Profiled runs are not FPS
benchmarks.

### Earlier contact-graph comparison

The contact-graph extension (`73d6750c…`, 13 November 2026) is installed in the
standalone solver and this project's solver submodule. It extends captured
force evaluation to an already authorized opening while the accepted tip is
outside the tissue. Fresh geometric certificates still reject new punctures,
opening changes and uncertain paths to the original force evaluation.

**60 FPS has not been reached.** A two-per-variant ABBA comparison on the GB10
measured **11.976 → 12.547 insertion FPS**, pooled over frames 102–269 of the
same 360-frame workload, excluding drawing. This is about 4.8%; individual
baseline runs ranged from 11.427 to 12.581 FPS and candidate runs from 12.075
to 13.057 FPS. These small samples do not establish a general speedup or a
confidence interval. Force-graph fallbacks fell from 127/116 to 40/38.

Eight scenes passed all 2,880 observed physical frames and accepted-clock
checks at **35.426 aggregate insertion steps/s**, or **4.428 FPS per scene**.
The earlier composition measured 35.590 aggregate steps/s, so an eight-scene
throughput improvement is not established.

| Full physical workload | Insertion rate | Whole-sequence rate |
|---|---:|---:|
| Contact graph extension, one scene, first paired run | 12.0745 FPS | 17.4544 FPS |
| Contact graph extension, one scene, second paired run | 13.0571 FPS | 18.3728 FPS |
| Previous composition, corresponding baseline runs | 11.4270 / 12.5812 FPS | 16.9229 / 18.0689 FPS |
| Contact graph extension, eight MPS scenes | 35.426 aggregate steps/s | 51.901 aggregate steps/s |
| Previous composition, eight MPS scenes | 35.590 aggregate steps/s | 52.608 aggregate steps/s |

The full selected wound remains active: 7,205 nodes and 29,160 tetrahedra.
Each default frame retains four coupled intervals and four native MuJoCo
microsteps per interval. The free rigid needle, frictional grasp, thread
collisions, materials, fixed boundaries, residual checks, rollback and numerical
budgets remain intact. Numerical and physical-state validation does not certify
stitch quality.

The earlier outside-capture runtime candidate passed the 1,021-case CUDA suite, with three skips and
five expected failures. Promotion removed only a redundant source-mirroring
test and its copied-source fixture, retaining exact runtime bytes and every
functional test. The installed focused suite passed all 62 cases, and the complete installed
CUDA suite passed 1,020 cases in 201.815 seconds (three skips and five expected
failures). All 8,947 source and asset hashes stayed unchanged during validation.
Runtime Python
sources match between both checkouts.

The extension builds on captured preparation, cooperative shaft projection,
bounded fresh surface-facet scratch, exact scoped host-wrench reuse and worker
BLAS limits. FEM still verifies the explicit FP64 residual of the current
normalized compact matrix against the rounded FP32 Krylov solution. This
certificate catches recursive-residual drift without weakening the configured
linear-action or physical acceptance budgets.

### Earlier outside-capture Nsight trace

The outside-capture baseline trace covers late insertion frames 219–259 before enabling the analytic option.
All 41 requested worker command ranges are present. There are **721,857 kernel
records, of which 694,858 (96.3%) are CUDA graph nodes**. No dropped CUDA records
were reported; generic OS-runtime coverage warnings remain.

Physics ranges occupy 6.072 s. Traced kernel/copy activity occupies a 3.020 s
union inside those ranges, or 49.7%. This is device-work coverage, **not SM
occupancy or utilization**. Observation accounts for 86.5 ms, about 1.4% of
worker command time.

The dominant remaining issue is repeated coupled work: **1,846 native trial
batches for 167 accepted intervals**, with 256 ALM dual updates and one adaptive
refinement. The window has 28 force-graph fallbacks, 945 host-wrench reuses and
733 remaining repeated native readbacks. Capturing most kernels has not removed
the CPU/GPU dependency between successive nonlinear trials.

| Summed GPU kernel group | Time in the profiled window |
|---|---:|
| Physical contact and geometric queries | 340 ms |
| Fused compact Chebyshev operations | 279 ms |
| BVH and triangle/edge preparation | 255 ms |
| Krylov vector updates and loop control | 254 ms |
| Krylov reductions | 254 ms |
| Sparse matrix–vector products | 235 ms |
| Device copy/set kernels | 159 ms |
| Contact preconditioner actions | 156 ms |
| Cooperative shaft preparation/search | 112 ms |
| Explicit residual/certificate operations | 69 ms |

These are summed kernel durations, not additive end-to-end percentages. Other
kernel symbols are preserved in the full audit. Actual device copies occupy
about 53 ms in worker command ranges. CPU CUDA-copy API timing includes waits
for producer work and backpressure; it is not a measure of transfer bandwidth.
The profiled run includes instrumentation overhead and is not an FPS benchmark.

### Numerical experiments

A GPU FSAI8 preconditioner passed current-matrix residual checks and complete
one- and eight-scene procedures. Its 12.762 insertion FPS and 36.314 aggregate
steps/s are too close to the available baselines to establish an overall gain.
A frozen rigid-response SPD metric and retained inverse-history proposals
increased work and were not installed.

Parallel assembly and an FP32 coefficient guess reduced the small Schur solve's
59-packet total from 5.176 ms for the host round trip to 3.800 ms on the GPU.
The warm integrated procedure passed at 12.794 insertion FPS versus 12.553 for
a matched baseline; whole-sequence rates were 18.156 versus 18.131. Work counts
also varied, so the microbenchmark improvement does not establish a material
full-scene speedup. The original current-operator certificate and PCG remain
mandatory in this experiment.

The analytic contact-response candidate builds separate position and velocity
responses from four already executed native microsteps. It adds no finite-
difference native integrations. Reduced six-column solves and deferred unused
Anderson recovery lowered its preparation overhead. With the outside graph
extension it completed a single-scene run at **13.441 insertion FPS**, 19.236
whole-sequence FPS, 6,003 native batches and zero adaptive refinements.

Its immediate eight-scene comparison was **38.565 → 39.212 aggregate insertion
steps/s**, or 4.821 → 4.902 FPS per scene. That is only 1.7% in one pair; the
older 35.426 run is not a matched baseline for this comparison. These private-carrier results remain historical evidence and do not replace the
final public-source comparison below.
Mixed-surface Newton, a fresh surface-cap derivative and deferred preconditioner
recovery did not outperform this shaft-only version and remain isolated.

The public `ee70a741…` source passed **1,087 CUDA tests in 210.333 seconds**,
with five skips and five expected failures. On that same source tree, the public
option measured **12.029587 → 13.688293 insertion FPS** (off → on), and
17.494620 → 19.435965 whole-procedure FPS. Both runs passed all 360 observed
physical frames. Native batches changed from 7,565 to 5,979. This single pair
is not a confidence interval or a universal speedup, and it does not isolate
per-iteration cost from the changed nonlinear trajectory.

Both final public eight-scene runs passed all 2,880 observed frames each. The
same-carrier pair measured **38.362491 → 42.495529 loaded aggregate steps/s**
(off → on), or **4.795311 → 5.311941 FPS per scene**. Whole-procedure aggregate
rates were 55.563782 → 59.943630 steps/s. The loaded gain is 10.77% in this
single pair; the earlier private-composition pair gained only 1.7%, illustrating
run and source variation. Neither pair establishes a universal speedup. The 66-path promotion has completed in both solver checkouts and keeps the
analytic option **off by default**. The separate installed CUDA suite and ordinary Docker CLI checks also passed,
as recorded above. Frozen-source and installed-source checks retain separate
provenance.
The report's `public-validation.json` records the exact source, CUDA log and
lossless raw on/off timing copies. Its builder updates completed eight-scene
results only after checking the same source manifest and physical pass.

Preallocated pinned readbacks produced no established gain: 13.101 loaded FPS
versus 13.492 for their unchanged control, with 6,269 versus 5,956 native batches.
They remain isolated; producer waits, rather than bulk transfer bandwidth,
dominate measured readback wall time.

The earlier private-composition Nsight capture has 651,997 kernel records, 628,730
of them graph nodes, over the same 41 late frames. Physics wall union is 5.738 s
and CUDA activity union is 2.694 s; 1,519 native trial batches produce 164 accepted
intervals with no refinement. Actual copies occupy about 48.5 ms in worker ranges.
A separate reduced-RHS CPU profile measured 2.193 s in device NumPy readbacks
and 0.336 s in 6,200 native MuJoCo microsteps. The readbacks include waits for
preceding GPU computation. These measurements identify repeated nonlinear work
and dependent synchronization, not bulk transfer bandwidth, as the main problem.

An early current-matrix FP64 certificate passed 47 CUDA tests and skipped CG
in 542 of 6,033 retained solves (about 9%). It nevertheless slowed the complete
loaded window to 13.216 FPS versus 13.680 for the unchanged analytic control.
The added check cost outweighed the saved initialization, so it was not installed.

The final analytic joint-dual experiment produced five extra proposals, all
rejected by fresh residuals, and measured 13.638 versus 13.630 loaded FPS for
its control. It was not installed. Its original focused suite also had one
endpoint-parity outlier; unchanged repeated parent/candidate controls passed
but did not conclusively explain that outlier. No tolerance was relaxed.

A final projected tangential-multiplier relaxation experiment passed all 28
focused CUDA tests and retained the original physical residual, normal update,
rollback and acceptance budgets. At relaxation 1.5 it measured **13.109 insertion
FPS**, versus **13.365 FPS** for the unchanged control, with 1,221 versus 949
dual updates and one versus zero adaptive refinements. A launch-only sensitivity
check at 1.25 used identical runtime bytes and measured **13.722 FPS**, 1,201
dual updates and no refinement. All three completed the full 360-frame physical
and native-clock checks. The small single-run difference at 1.25 does not
establish a repeatable gain; neither variant was installed. These checks do not
certify successful stitch placement. The interactive report preserves all
three raw timings, exercised-option counters, source manifests and test evidence.

The [new interactive timing and bottleneck report](../third_party/newton-solver-suturebot/nsys/results/fem_needle_grasp-2026-11-13-renewed/index.html)
contains frame latency plots, the latest kernel audit, paired comparisons and
lossless original timing data with hashes. The
[previous report](../third_party/newton-solver-suturebot/nsys/results/fem_needle_grasp-2026-11-13-composed/index.html)
retains its phase-specific Nsight recordings, earlier comparisons, and an actual
160-evaluation coupling stall. Generated artifacts remain ignored by Git.
Experiments remain separate from the installed runtime until validated.

The historical measurements below predate the current composition and native
automatic-reset guard. They are not current correctness-certified baselines.

## Measure one loaded insertion first

The [physical insertion benchmark](../scripts/benchmark_insertion.py) runs the
procedural grasper, rigid needle, FEM tissue and contacting thread through one
entry/exit without training or a viewer:

```bash
./docker/run.sh -- python scripts/benchmark_insertion.py \
  --output .cache/performance/insertion.json
```

Require `status: complete` and `physical_passed: true` before comparing timings.
`performance.loaded_window` measures frames 102–269 of the default 360-frame
procedure, including controller, physics and normal observations. This default
window includes first contact and sustained insertion for the recorded stitch.
Use the same window in both comparison runs.
Initialization is separate; keep it and complete-run timing when evaluating
startup changes.
Repeat with the persistent cache warmed, retain identical mesh/substeps/solver
budgets, and run competing trials sequentially. Add `--pool` to include the
viewer's worker communication. This is simulation throughput; live drawing and
display synchronization add their own cost. Graph, transfer and predictor
counter deltas identify which work was reused. Reports belong under ignored
`.cache/`; this one-scene procedure does not replace the scaling gate below.

Articulated MuJoCo dynamics still run on the CPU. FEM, thread updates and
native state-transfer kernels reuse CUDA graphs, but the complete articulated
convergence loop is not one GPU graph. Its CPU/GPU synchronization therefore
still limits step latency. MPS shares GPU execution among independent workers;
it does not remove the dependency between rigid and tissue solves in one scene.

## Historical surface-contact convergence measurements

The initial surface-only preconditioner applied before the first accepted
needle track. The current solver also combines surface and shaft search
curvature when both contacts are active. The historical experiment below
measured the initial surface-only change. It records the facets already visited
by the original force kernel and uses a positive friction approximation to
reduce repeated slip reversals during convergence. The actual surface law,
rigid grasp, tissue mesh, thread, solver tolerances and acceptance checks stay
the same. The free-needle examples and public coupler retain their original
default; unsupported or invalid recordings use the existing search path.

In a paired GB10 Docker run with warm caches, the same full 360-frame,
one-worker pool workload improved from **7.36 to 7.94 loaded steps/s**.
First-contact frames 106–117 fell from 2.637 s to 0.905 s and from 976 to 333
native rigid trial integrations. Frames 118–269 remained approximately
20.12 s in both runs: the improvement is concentrated at initial contact.
Both runs completed the physical insertion and retained the same four
substeps, native 200/50 iteration budgets and rigid tolerance of `1e-12`.
These are paired simulation measurements, not drawing FPS or a guarantee
for a different GPU or contact trajectory.

An eight-worker MPS run of the same complete procedure passed every scene and
measured **16.89 aggregate loaded steps/s**. Compare equivalent scene counts
and MPS settings before attributing a throughput difference to this change.
The paired eight-worker baseline failed force convergence in one worker before
finishing the procedure; its incomplete timing is excluded, so this pair does
not establish an eight-worker speedup.
A completed baseline repeat measured 12.86 aggregate loaded steps/s, compared
with the candidate's 16.89. One baseline worker needed 45 step refinements;
the candidate workers needed one to three each. An earlier successful baseline
measured 15.82, so contact-refinement variability materially affects these
single-run comparisons. Repeat both configurations before treating the observed
throughput difference as a general expectation.
The `surface_pc_applications`, `surface_pc_selection_changes` and
`surface_pc_graph_captures` / `surface_pc_graph_launches` counters distinguish
contact preconditioning and reuse from ordinary force/FEM graph activity.
They are host counters and add no device readback. Raw benchmark and profiler
artifacts remain outside the tracked project.

## Profile the physics

Measure throughput without a profiler first, then collect a CUDA/NVTX timeline
using Nsight Systems and the optional `nvtx` package in the same environment.
Tracing graph nodes exposes the individual solver kernels and adds overhead.
CPU sampling is optional:

```bash
mkdir -p .cache/performance/profile
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node \
  --capture-range=nvtx --nvtx-capture=profile@suturebot-insertion --capture-range-end=stop \
  --output .cache/performance/profile/insertion \
  .venv/bin/python scripts/benchmark_insertion.py --annotate \
  --cprofile .cache/performance/profile/python.prof \
  --output .cache/performance/profile/insertion.json
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
  .cache/performance/profile/insertion.nsys-rep
```

This captures the benchmark's default loaded window; keep the same window and
physical configuration in the unprofiled comparison. Graph launch, memcpy and
stream-synchronization **API durations include host waiting**. They are not
independent GPU costs and must not be added to kernel durations. Read transferred
bytes and device-copy durations from the memory reports before attributing a
bottleneck to bandwidth. A long host memcpy call can accompany a tiny transfer
that waits for its producer. Kernel percentages describe summed kernel time,
not a percentage of end-to-end wall time.

Nsight Compute adds per-kernel hardware counters. Counter access is separate
from CUDA execution and Nsight Systems tracing: `ERR_NVGPUCTRPERM` means the
current account lacks counter permission. An administrator can authorize a
bounded profiling session without changing the project's normal Docker defaults
or permanently changing driver settings. Profilers and timing runs must execute
sequentially on the same GPU.

For a focused reproduction, freeze an actual compact FEM matrix, RHS, inverse
diagonal and Chebyshev coefficients after a representative physical step. Keep
the sparse layout (`row_counts=None` for compact storage), solver tolerance and
iteration budget unchanged. Warm the solve before collecting a few selected
kernel launches. A counter probe may disable graphs to isolate kernels; record
that difference and keep graphs enabled in separate CUDA-event timing. The
audited fixture has 5,364 free nodes and 65,902 3x3 blocks. This reproduces the
linear solve, **not** nonlinear contact retries,
assembly, MuJoCo/thread coupling or complete-scene throughput. Batched variants
must check residuals separately for every world. Comparing against serial
captured solves does not establish an advantage over concurrent MPS workers.
If implementing packed solves, compare small groups of four or eight systems
against one larger batch: larger grids can lose matrix/vector reuse across
iterations. Retain independent convergence thresholds and acceptance/reset state
for every world. This is a solver architecture experiment, separate from choosing
the number of processes in the existing MPS backend.

On the original counter-capture fixture, before the installed packed matvec
change, the sparse matvec launched 63 blocks of 256 threads
(about 0.22 waves per SM); CG/Chebyshev vector updates launch 21 blocks, and
final reductions only one or two. The sparse-load counter analysis also shows
excess sectors relative to ideal access. These findings support investigating
small-grid utilization and memory access patterns; they do not establish
saturated memory bandwidth or prove a proposed kernel rewrite is faster.

Short kernels are sensitive to replay, cache state and changing GPU clocks.
Do not interpret instrumented kernel duration as normal latency, or trust an
out-of-range achieved-occupancy percentage. Use launch geometry and consistent
counter evidence to form a hypothesis, then test it with unprofiled CUDA-event
measurements and the complete physical benchmark. NVIDIA describes the replay
and memory save/restore behavior in its
[Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay).

## Generate the required eight-scene gate

From the repository root, after [building the Docker image](../docker/README.md):

```bash
./docker/run.sh --mps scale --steps 120
./docker/run.sh --mps native
```

This writes `outputs/docker/scaling.json`. The Docker `train`, `native` and
`play` aliases use that gate. For a local environment, use a separate report:

```bash
uv sync --locked --extra isaaclab
scripts/with_mps.py .venv/bin/suturebot-scale \
  --control-mode physical_grasp --num-envs 8 --steps 120 \
  --output outputs/scaling.json
scripts/with_mps.py .venv/bin/python scripts/check_native.py \
  --gate outputs/scaling.json
```

The gate exercises independent gripper and jaw commands above the tissue.
Checks cover concurrent worker intervals, physical time advancement, finite
state, positive tissue volume, fixed boundaries, distinct action responses,
independent body layouts, jaw actuation, solver failures and selective-reset
isolation. It does not certify needle insertion, a load-bearing grasp over a
trajectory, or learned task completion.

Training validates the gate against the current solver source, physical
configuration, dependency versions, assets and GPU identity. Re-run it after
those change, and generate separate gates for host and container environments.
A gate must cover at least eight scenes and at least the requested training
scene count. Changing `free_needle` to `physical_grasp` requires a new gate.

The JSON separates startup from measured stepping. Use
`environment_steps_per_second` for aggregate throughput and
`vector_steps_per_second` for the rate of whole-batch control steps. Median
and p95 step latency and the fraction of overlapping worker intervals are
also reported. Timing excludes startup, warmup and reset; it includes physical
stepping and observation transfer, without policy training or stereo rendering.
Failed gates withhold throughput fields. Overlapping worker intervals do not
prove simultaneous GPU-kernel residency.

## Compare scene counts and end-to-end cost

First complete the single-scene insertion and eight-scene gate above. Then
measure the same loaded insertion with 8, 16 and 32 scenes, running each command
only after the preceding report has `status: complete` and
`physical_passed: true`:

```bash
./docker/run.sh --mps -- python scripts/benchmark_insertion.py \
  --pool --envs 8 --output .cache/performance/insertion_8.json
./docker/run.sh --mps -- python scripts/benchmark_insertion.py \
  --pool --envs 16 --output .cache/performance/insertion_16.json
./docker/run.sh --mps -- python scripts/benchmark_insertion.py \
  --pool --envs 32 --output .cache/performance/insertion_32.json
```

Compare `performance.loaded_window.env_steps_per_s`: completed scene steps
divided by wall time. For example, eight scenes each advancing ten steps per
second produce 80 aggregate steps/s. Keep the default mesh, four substeps,
360-frame procedure, observation payload and frames 102–269 measurement window
identical. Inspect every scene's final diagnostics and controller status;
stopped workers do not count as throughput. Window solver counters describe
scene zero, while final diagnostics contain all scenes. Pool coupling evaluation
counts are unavailable and reported as `null`.

Run trials sequentially on an otherwise idle GPU and retain separate outputs.
Repeat successful counts with warmed caches to measure variability. Compare
the same commands without `--mps` to measure whether MPS helps this workload.
Choose the count with the best completed aggregate throughput that fits memory.
The current worker backend runs native MuJoCo on the CPU and each FEM solver on
the GPU; MPS schedules those independent workers. A true batched MuJoCo-Warp
backend is a different architecture and needs full coupled-physics validation
before its rigid-only benchmark can be used to predict suturing throughput.

Generate a matching unloaded gate for any count selected for training:

```bash
./docker/run.sh --mps scale --num-envs 8 --steps 120 \
  --output outputs/docker/benchmark_8/scaling.json
./docker/run.sh --mps scale --num-envs 16 --steps 120 \
  --output outputs/docker/benchmark_16/scaling.json
```

Compare successful reports with identical physical settings, and repeat trials
to assess variability. More scenes can reduce aggregate throughput through
CPU scheduling, synchronization or GPU contention. If selecting a different
count, pass its report explicitly to training with `--gate` and set
`--num-envs` accordingly. Retain an eight-scene gate for the native smoke check.

Use `./docker/run.sh --mps preview` to measure a short stereo-rendering workload;
its report separates physical stepping and rendering time. For actual training
cost, run your selected stage and policy configuration into a new output
directory and inspect its log. Episode resets rebuild selected physical scenes
to clear solver and contact history, so short episodes can have substantially
different costs. No solver tolerance should be relaxed just to improve a
benchmark number.

## Optional independent procedural collection

The [independent rollout benchmark](../scripts/benchmark_independent_rollouts.py)
lets each worker run its own unchanged procedural controller and observations.
Workers synchronize only before frame 102 and after frame 269, so an adaptive
physics step in one scene does not hold every other scene at that same frame.

```bash
./docker/run.sh --mps -- python scripts/benchmark_independent_rollouts.py \
  --envs 8 --output .cache/performance/independent_8.json
```

This runs the same 360-frame procedure, four substeps and full observations as
`benchmark_insertion.py`. It includes each worker's controller, action, physics
and observation work. Every scene must finish six physical seconds, enter and
exit the tissue, complete the held-grasp arc, and pass final tissue/rigid-state
integrity checks. Failed or incomplete runs withhold throughput. Source and
physical-asset fingerprints identify the measured workload.

For `N` workers, `performance.loaded.env_steps_per_s` is
`N * 168 / (max(finish_i) - min(start_i))`, using the worker start/finish times
at the two measurement boundaries. The report also gives
`N * 168 / max(finish_i - start_i)` and the release skew; neither includes
barrier waiting. Per-worker p50/p95 durations, startup and complete-run timing
are separate. Compare successful runs with the same MPS setting, source,
physics parameters and observation payload; contact refinements can cause
substantial run-to-run variation.

These are aggregate collection steps per second, not per-scene drawing FPS.
This optional script does not change `ParallelSutureScenes`, its synchronous
vector-policy interface, training or the required scaling gate.

## MPS operation and interruption

The Docker `--mps` option invokes `scripts/with_mps.py`. The same wrapper can
launch local executables directly:

```bash
scripts/with_mps.py .venv/bin/suturebot-train \
  --mode teacher --stage approach --num-envs 8 --iterations 128 \
  --gate outputs/scaling.json --output logs/new_approach_teacher_mps
```

The launcher needs Linux, an MPS-compatible NVIDIA device,
Python 3 and `nvidia-cuda-mps-control`. It uses only the Python standard library
and respects `CUDA_VISIBLE_DEVICES`, starts a private daemon and stops only that
daemon.
It does not change GPU compute mode. Local-run logs remain in the printed
temporary directory; Docker removes its container-local temporary files on exit.
BLAS/OpenMP thread counts default to one; use
`SUTUREBOT_CPU_THREADS` only after measuring its effect.

For graceful interruption, run `.venv/bin/suturebot-*` or `.venv/bin/python`
directly after `uv sync`; inside Docker use the image's `suturebot-*` or
`python`. Do not put `uv run` between the wrapper and Python: the installed uv
does not forward the wrapper's parent-only SIGINT to its Python child.

Ctrl-C first interrupts the application parent, allowing it to save artifacts
while its workers remain available. `SUTUREBOT_INTERRUPT_GRACE_SECONDS`
sets a 1–120 second grace, default 10. Remaining owned processes then receive
TERM and, after another five seconds if needed, KILL. The private MPS daemon
is stopped afterward. Normal exit codes are preserved; an interrupted wrapper
returns 130. A native operation that does not return can exhaust this grace.

For a bounded local evaluation, put GNU `timeout --signal=INT --kill-after=30s`
and a duration before the MPS command. Its exit code is normally 124 when the
deadline is reached, even if the child saves a partial report. Default TERM
does not request Python's interruption-reporting path. Partial evaluation
reports identify completed first-episode outcomes and leave unfinished worlds
unknown; a timeout is not evidence that every world failed.

## Optional legacy contact benchmark

`scripts/benchmark_contact.py` exercises the explicit six-action `free_needle`
backend with a geometric insertion trajectory. It does not benchmark the
default physical gripper or its contacting thread and cannot produce a
physical-grasp training gate:

```bash
./docker/run.sh --mps -- python scripts/benchmark_contact.py \
  --envs 8 --frames 340 --reset-timing \
  --output outputs/docker/legacy_contact_new.json
```

This script records stepping separately from optional reset timing and
atomically saves the physical report before attempting resets. Read
`physical_complete`, `physical_passed`, `reset.requested`, `reset.completed`,
`status` and `phase` before interpreting a result. Interrupted reset checks do
not erase completed stepping measurements, but do not establish reset success.
The reference ends at needle-tip exit; it is not a whole-needle extraction
test. The [feedback-reference guide](FEEDBACK_REFERENCE.md) describes the
separate legacy controller workflow.
