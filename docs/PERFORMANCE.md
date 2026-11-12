# Parallel simulation performance

Eight independent physical scenes passed the scaling gate before curriculum work
started. Each scene contains the authored wound tissue crop (7,205 particles and
29,160 tetrahedra), a dynamic curved needle, finite force Cartesian control, and
the source solver's contact, puncture, and friction mechanics. Four physical
substeps per 60 Hz action, the default nonlinear iteration budgets, and all
convergence tolerances are retained. The benchmark does not include thread or an
articulated robot.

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

## Use MPS

The optional launcher starts a daemon in a fresh private temporary directory,
runs the command and its workers, and shuts down only that daemon:

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-scale --num-envs 8 --steps 120
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-train \
  --mode teacher --stage approach --num-envs 8 --iterations 128 --output logs/approach_teacher
```

It requires Linux with `nvidia-cuda-mps-control`, `setsid`, `timeout`, and GNU `env` on the
path, and an MPS-compatible NVIDIA device. Existing `CUDA_VISIBLE_DEVICES` is
respected. It does not change the GPU compute mode or contact another daemon.
It sets BLAS/OpenMP thread counts to one before Python starts; override this with
`SUTUREBOT_CPU_THREADS` if measurements support a different value. Ctrl-C or TERM
is forwarded to the owned command process group, then its remaining workers are
stopped before daemon shutdown. The command's exit status is preserved. Private
logs remain at the printed temporary path for diagnosis.
The launcher resets inherited signal dispositions before starting Python, so
SIGINT also interrupts the command directly rather than waiting for cleanup.

The physics workers retain separate processes, model state, contact histories,
and reset ownership. MPS allows their CUDA work to share the device efficiently.
A native Isaac Lab training process also has its own CUDA context for rendering
and policy computation.

To reproduce the contact workload and reset checks:

```bash
scripts/with_mps.sh uv run --locked python scripts/benchmark_contact.py \
  --envs 8 --frames 340 --reset-timing --output logs/contact_8_mps.json
```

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
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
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
its first success time requires a new physical run with per-step tissue state.

Record a new video and preserve its actual final state with:

```bash
scripts/with_mps.sh uv run --locked python scripts/record_reference.py \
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
after subtracting the capsule radius, half the maximum sample gap, and a 1 nm
numerical margin. A winding-number test distinguishes an outside needle from one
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
