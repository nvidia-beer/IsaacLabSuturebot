# IsaacLabSuturebot

An Isaac Lab 3.0 project for a **single entry/exit needle throw using left and right
stereo cameras**. A privileged state policy learns with PPO, then a camera student
learns from that teacher on the states the student visits, following the
[NVIDIA tutorial](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/2026-10.0/train-a-robot-arm/index.html).

![Eight physical scenes: left and right camera in each row](docs/media/stereo_eight_scenes_192.png)

The current primitive is a curved needle driven by a finite Cartesian force/torque
servo through deformable FEM tissue: the held-needle part of the
[SutureBot](https://suturebot.github.io/) needle throw. **Articulated dVRK control,
pickup/handoff, trailing thread, and knot tying remain unimplemented here.**
The bundled `fem_dvrk` example provides measured-motion replay and visual references;
training advances the separate physical needle/FEM solver.
The original bundled `suturebot_rig.usda` also contains two actual PSM joint
chains with finite drives. A [CPU actuation diagnostic](docs/ARTICULATION.md)
verifies those available articulations; they are not connected to this training
backend's needle or tissue.
[Offline IK and grasp-clearance screening](docs/PSM_TRACE_IK.md) documents the
remaining robot integration work.

## Verified results and remaining work

Eight physical scenes passed the scaling gate before curriculum work began.
The following learned-policy results use the implemented single-pair simulator:

| Evaluated controller | Result | Selected local checkpoint |
| --- | --- | --- |
| PPO state approach teacher | 8/8 approaches from 0.7 mm reset perturbations | `logs/approach_teacher/model_125.pt` |
| Image-only stereo approach student | 8/8 approaches; blank and swapped inputs each 0/8 | `logs/approach_stereo_192/model_final.pt` |
| State entry/exit teacher, behavior cloning | 8/8 canonical exits; zero PPO updates | `logs/feedback_exit_bc_weighted/model_final.pt` |
| State entry/exit teacher, PPO with frozen normalization | 8/8 canonical exits in 205 steps after 32 PPO updates | `logs/exit_teacher_frozen32/model_final.pt` |
| Image-only stereo entry/exit student | 8/8 canonical exits in 198 steps; 8/8 at both 0.1 and 0.3 mm reset boxes; blank and swapped inputs each 0/8 | `logs/exit_stereo_replay192_from50/model_interrupted.pt` |
| State full-needle extraction policy, behavior cloning | 8/8 canonical extractions in 696 steps; zero PPO updates | `logs/extract_bc_canonical2000/model_final.pt` |

The selected PPO exit teacher completed sooner than its BC initializer
(205 versus 227 steps), with entry errors of 46.5 µm and exit errors of 24.3 µm
in these simulator trials. All eight worlds used the same noiseless canonical
start; this does not establish robustness to new starts, anatomy or cameras.
The recommended stereo exit checkpoint is the
[179-update replay continuation](docs/EXPERIMENTS.md#replay-continuation-interrupted-after-179-updates).
It completed 8/8 student-only canonical evaluations in 198 steps, with entry
errors of 47.9–49.9 µm and exit errors of 36.5–37.8 µm. A fresh recorded trial
also completed 8/8. Blank images produced eight timeouts without entry; swapped
eyes produced eight task failures without entry. This establishes image and
eye-order sensitivity in the tested scene, not general metric-depth estimation.
Its 179 new training updates comprise 96 assisted and 83 unassisted updates,
starting from the earlier `model_50.pt` student's 51 assisted updates. Evaluation
uses only the image policy. The requested 192-update training run was interrupted;
the exact evaluated `model_interrupted.pt` is recommended.

The earlier `model_50.pt` remains a successful historical comparison: 8/8 exits
in 217 steps, with approximately 0.150 mm entry and 0.668–0.672 mm exit error.
That earlier run's 192-update final model collapsed to 0/8. Additional training
and changed replay/update organization prevent attributing the newer result to
replay alone. These policies complete tip entry/exit; the needle is still partly
engaged in tissue, so this is not full extraction.

Learned full-needle extraction is verified for the **state policy** fitted for
2,000 epochs on canonical-start reference demonstrations: all eight scenes
completed in 696 steps (11.6 simulated seconds), with positive terminal
whole-shaft clearance bounds of 74.8–99.5 µm. The
[independent trace audit](docs/validation/extract_bc_canonical2000_audit.json)
binds the actual actions and checkpoint. These identical starts do not establish
recovery robustness, and **stereo-only extraction remains unverified**.
The earlier model fitted on reset-perturbed demonstrations
(`extract_bc_reset03_2000`) failed all eight trials; its
[failed trace](docs/validation/extract_bc2000_canonical_trace_analysis.json)
remains archived and is not selected.
Separate [translation-reset tests](docs/RESET_VARIATION.md) gave the recommended
stereo policy **8/8 successes at both 0.1 and 0.3 mm per-axis variation**, in
194–198 and 191–207 steps. The older student achieved 5/8 at 0.3 mm and the state
teacher 2/8. A fresh [0.3 mm trace audit](docs/validation/exit_stereo_replay179_reset03_trace_audit.json)
repeated 8/8 and confirms bit-identical initial needle/target poses and state
vectors to those earlier trials. The 0.1 mm comparison uses matched seed and
reset configuration without a new initial-pose trace. These small tests use the
same pair and camera; the reset amplitudes define a box, not a radius.
See [complete experiments and raw evidence](docs/EXPERIMENTS.md) for exact
checkpoints, errors, interrupted runs and limits.
The [selected checkpoint manifest](docs/validation/selected_checkpoints.json)
lists portable paths, SHA-256 hashes, training counts, and supporting evidence.

Open the existing local previews without launching physics:

```bash
cd /home/beer/Dev/Robotics/IsaacLabSuturebot
xdg-open docs/media/stereo_eight_scenes_192.png
# Learned stereo entry/exit: 8/8 canonical first episodes, then the outcome slate.
xdg-open docs/media/exit_stereo_replay179_video.mp4
# Learned stereo approach: 8/8 successful first episodes, then the outcome slate.
xdg-open docs/media/approach_stereo_evaluation.mp4
# Geometric reference, not a learned policy: full needle extraction in eight scenes.
xdg-open docs/media/reference_extraction_certified.mp4
```

For a live single-world viewport from a desktop terminal:

```bash
uv run --locked --extra isaaclab suturebot-play --checkpoint logs/exit_stereo_replay192_from50/model_interrupted.pt
```

The [interactive playback guide](docs/INTERACTIVE_PLAYBACK.md) includes the tested
viewport screenshot, controls, and display limitations. Formal training and
evaluation use eight independent worlds.

The [learned entry/exit clip](docs/media/exit_stereo_replay179_video.mp4) shows the
selected image-only policy acting without teacher assistance. Its
[fresh recorded evaluation](docs/validation/exit_stereo_replay179_video.json)
repeated 8/8 canonical successes. It depicts the held-needle primitive, with
no articulated robot or trailing thread. The
[learned approach clip](docs/media/approach_stereo_evaluation.mp4) is about
98 KiB: 0.367 seconds of sampled policy input plus a two-second outcome slate.
It shows eight scenes with two 192×144 eye views each, not learned insertion or
exit. Its [fresh evaluation report](docs/validation/approach_stereo_video.json)
records 8/8 successes in 13–22 control steps and 34.21 seconds of wall time.
The stereo preview is about 132 KiB and the certified reference video about
288 KiB. Selected weights and primary run artifacts remain in ignored `logs/`
and `outputs/` directories; keep each periodic checkpoint's adjacent `run.json`
when copying it. Reports, previews and selected compact audit traces are tracked
under `docs/`. The current stereo approach checkpoint is approximately 34 MiB.

## Install

Linux x86-64 or ARM64, Python 3.12, `uv`, and an NVIDIA CUDA 13-compatible driver.
Validated hardware: DGX Spark / GB10.

Run installation commands from the repository root. The existing workspace is
`/home/beer/Dev/Robotics/IsaacLabSuturebot`. For a separate checkout on this machine,
choose an unused destination, for example:

```bash
git clone /home/beer/Dev/Robotics/IsaacLabSuturebot /path/to/new/IsaacLabSuturebot
cd /path/to/new/IsaacLabSuturebot
```

Then initialize the pinned solver before resolving Python dependencies:

```bash
git -c protocol.file.allow=always submodule update --init --recursive
uv sync --locked --extra isaaclab
uv run --locked --extra isaaclab pytest -q -m 'not integration'
```

A [fresh-clone setup smoke](docs/validation/fresh_clone_setup_1dd5dda.json)
passed on ARM64 at revision `1dd5dda`, including the pinned submodule,
`uv sync --locked --extra isaaclab --offline`, native imports and all five CLI
help commands. It used the existing dependency cache with CUDA disabled;
cold-cache downloads and x86-64 installation were not tested by that check.

The solver is a Git submodule at `third_party/newton-solver-suturebot`, sourced from
`/home/beer/Dev/Robotics/NewtonSolvers/newton-solver-suturebot`. The local URL is
intentional; substitute a shared remote when moving to another machine. Prepared
assets are bundled in the submodule; the original dataset is optional.
If the source solver checkout lives elsewhere, set its URL locally before
initialization with
`git config submodule.third_party/newton-solver-suturebot.url /path/to/newton-solver-suturebot`.
That source must contain the pinned commit; this setting does not choose a new
solver revision.
The tested solver pin is `79fb7e3c642d4aefc1ae11b68994c2bd99d12e0f`;
`git submodule status` shows the checked-out revision. Updating the local source
repository does not advance this pin automatically. Keep the recorded pin when
reproducing the selected checkpoints, and rerun the scaling gate after changing
physical sources or assets.

Isaac Lab uses the tutorial's release commit. Newton is overridden to **1.8.0**,
required by the solver, with Warp 1.17/cu13 and MuJoCo/MuJoCo-Warp 3.17. A small
model-builder compatibility adjustment lives in this repository; installed
packages are not patched.

A fresh clone contains no trained weights or `outputs/scaling.json`. Run the
eight-scene gate below before training or playback. To reuse the selected local
policies, copy the exact checkpoint files and any required `run.json` sidecars
from the original workspace into the same relative `logs/` paths. The
[manifest](docs/validation/selected_checkpoints.json) gives their hashes and
sidecar requirements. Otherwise use the fresh training commands; the existing
checkpoint-evaluation examples require those weights first. Dependency
installation downloads the locked packages and Isaac Lab source. Video output
additionally requires ffmpeg with libx264; live playback needs a working desktop
OpenGL display.

## Pass the eight-scene gate first

```bash
uv run --locked --extra isaaclab suturebot-scale --num-envs 8 --steps 120
uv run --locked --extra isaaclab python scripts/render_stereo.py --num-envs 8
uv run --locked --extra isaaclab python scripts/check_native.py
```

Eight concurrent spawned workers own independent MuJoCo models, FEM state,
contact history, and actions. The gate checks finite states, positive element
volumes, exact fixed boundaries, actual motion, concurrent worker intervals,
and selective-reset isolation. Each scene preserves **7,205 vertices and 29,160
tetrahedra** from Wound 1, with the source material and numerical tolerances.

Training and native environment creation require `outputs/scaling.json`. Evidence
is bound to sources, physical assets, integration settings, dependency versions,
and GPU identity. Rerun the gate after changing them, or before increasing the
number of worlds. Reset seeds and free-air reset perturbations may vary.

The latest GB10 scaling gate measured **87 environment steps/s above tissue**.
A controlled CUDA MPS contact comparison measured **55.92 environment steps/s
with eight scenes versus 39.95 with sixteen**, preserving mesh resolution and
solver tolerances. Eight remains the default: it had about 40% higher aggregate
contact throughput in this comparison. The optional launcher
starts and cleans up a private MPS daemon:

```bash
scripts/with_mps.sh .venv/bin/suturebot-train --mode teacher --stage approach --num-envs 8 --iterations 1000 --output logs/new_approach_teacher
```

Run `uv sync --locked --extra isaaclab` first, then invoke the installed
`.venv/bin/suturebot-*` executable or `.venv/bin/python` directly inside the MPS
launcher. The installed `uv run` does not forward the launcher's parent-only
SIGINT to Python, so it cannot be used for the graceful interrupted-report path.
Historical experiment commands are preserved as records; use the direct
commands here for new runs. See [launcher behavior](docs/PERFORMANCE.md).

Use this as an alternative to the teacher command below.

These are independently owned process scenes. Contact, host synchronization and
physical resets remain bottlenecks. See [performance and reproducible
benchmarks](docs/PERFORMANCE.md) and [validation](docs/VALIDATION.md).
These benchmark rates are not sustained training throughput: a later PPO rollout
collection took 298 seconds. Both scene counts now completed contact stepping;
physical reset timing at sixteen scenes remains unmeasured.

The [eight-scene stereo reference video](docs/media/reference_extraction_certified.mp4)
shows physical insertion and complete needle extraction. It uses a geometric
reference controller. [Learning experiments](docs/EXPERIMENTS.md) separately
report the evaluated PPO and camera policies.

## Train and evaluate

```bash
# Privileged state PPO teacher.
uv run --locked --extra isaaclab suturebot-train --mode teacher --stage approach --num-envs 8 --iterations 1000 --output logs/new_approach_teacher

# Student acts, frozen teacher labels; two consecutive left/right RGB pairs.
uv run --locked --extra isaaclab suturebot-train --mode student --stage approach --num-envs 8 --iterations 1000 --checkpoint logs/new_approach_teacher/model_final.pt --output logs/new_approach_student

# One independently counted episode per environment, with fresh seeded resets.
uv run --locked --extra isaaclab suturebot-evaluate --controller teacher --stage approach --checkpoint logs/new_approach_teacher/model_final.pt --output outputs/new_approach_teacher_evaluation.json
uv run --locked --extra isaaclab suturebot-evaluate --controller student --stage approach --checkpoint logs/new_approach_student/model_final.pt --output outputs/new_approach_student_evaluation.json
```

These commands create new runs; finish the teacher before starting its student.
Choose another unused output name if you have already run either example.

Checkpoint creation validates the learning pipeline; task mastery requires a
separate evaluation. Reports identify controller, stage, success rate, timeouts,
and accepted entry/exit errors. Reference-control reachability is not learned
policy success.

Resume with `--checkpoint` and a fresh `--output` directory. Existing run
directories are protected because periodic checkpoints depend on their original
`run.json` for task and observation metadata.

Optional workflows are documented separately:

- [Reference-informed teacher initialization](docs/REFERENCE_INITIALIZATION.md):
  Newton simulator demonstrations, CPU behavior cloning, then optional PPO.
- [Student weight transfer between stages](docs/STUDENT_INITIALIZATION.md):
  `--student-initial-checkpoint` transfers a prior student's weights while using
  the new stage's separately selected teacher and a fresh optimizer.
- [Teacher action guidance](docs/TEACHER_GUIDANCE.md): optional warmup and decay
  of teacher control during student training; evaluation uses the student alone.
- [Expert/recent replay](docs/REPLAY_DISTILLATION.md): optional student training
  on retained physical observations, with explicit fresh-run checkpoint semantics.
- [Teacher optimizer settings](docs/TRAINING_OPTIONS.md): explicit learning-rate
  and schedule overrides applied after checkpoint loading.
- [Recorded training curves](docs/TRAINING_CURVES.md): CPU plots and provenance
  snapshots of logged losses, rollout timing, success, and teacher guidance.
- [Numerical evaluation traces](docs/EVALUATION_TRACES.md) and
  [student evaluation video](docs/EVALUATION_VIDEO.md): optional recordings with
  first-episode accounting and exact checkpoint provenance.

Evaluate the selected learned stereo **entry/exit** checkpoint and record its actual
policy images, including the newest left/right pair from its temporal input:

```bash
scripts/with_mps.sh .venv/bin/suturebot-evaluate \
  --controller student --stage exit --num-envs 8 --seed 123 \
  --episode-seconds 12 --reset-position-noise 0 \
  --checkpoint logs/exit_stereo_replay192_from50/model_interrupted.pt \
  --output outputs/new_selected_exit_student_video.json \
  --video outputs/new_selected_exit_student_video.mp4
xdg-open outputs/new_selected_exit_student_video.mp4
```

This command requires ffmpeg with libx264 and performs a fresh physical evaluation.
Completed panes hold their last sampled pre-action view and are labeled; they
are not presented as exact terminal states. A final slate reports actual outcomes.
The recommended interrupted checkpoint embeds its metadata. Keep the original
run metadata with it for provenance; earlier periodic checkpoints require their
adjacent `run.json`.

Evaluate the selected learned **state-policy extraction** separately:

```bash
scripts/with_mps.sh .venv/bin/suturebot-evaluate \
  --controller teacher --stage extract --num-envs 8 --seed 123 \
  --episode-seconds 14 --reset-position-noise 0 \
  --checkpoint logs/extract_bc_canonical2000/model_final.pt \
  --output outputs/new_selected_extraction_evaluation.json \
  --trace-output outputs/new_selected_extraction_evaluation.npz
```

This checkpoint consumes privileged simulation state. It is a behavior-cloned
policy with zero PPO updates, and its evaluation uses no geometric controller.

[SutureBot's task decomposition](https://suturebot.github.io/) is
needle pickup, needle throw and knot tying. The local dataset uses
`1_needle_pickup`, `2_needle_throw` and `3_knot_tying`, with recovery siblings.
The four stages below subdivide **only the needle-throw primitive**. They start
with the needle already held and use explicit stage selection; they do not
implement pickup, bimanual handoff, thread pulling, knot tying or a high-level
policy that chooses among the dataset's tasks.

| Stage | Completion condition |
| --- | --- |
| `approach` | Recover the canonical pre-entry pose from a small free-air reset perturbation; any puncture fails the trial. |
| `insert` | First accepted physical entry lies within 1 mm of the material entry goal. |
| `exit` | Valid entry followed by an accepted outward exit within 1 mm of the exit goal. |
| `extract` | Valid entry/exit, certified clearance of the entire needle from the deformed pad, negligible shaft engagement and linear speed below 10 mm/s; no angular-speed or dwell requirement, and no thread pull-through certification. |

Select later stages with `--stage insert`, `exit`, or `extract`. Promotion is
explicit, not based on an iteration counter. Later stages start at the canonical
pre-entry pose and retain earlier requirements. Resets never invent an insertion
tunnel. Intermediate wound-gap crossings are permitted; a wrong first entry
permanently fails the episode. Run a physical reachability reference separately:

```bash
uv run --locked --extra isaaclab suturebot-evaluate --controller reference --stage exit --output outputs/reference_exit.json
```

The extraction criterion uses a conservative geometric bound over the entire
needle capsule and full pad. See the [clearance proof and archive checker](docs/EXTRACTION_CLEARANCE.md).

## Observations and controls

- Six normalized actions increment Cartesian position/rotation targets. The
  solver applies finite forces; actions never overwrite physical poses. Zero
  holds the last target. Control is 60 Hz with four normal physics substeps and
  adaptive convergence safeguards.
- Teacher/critic: 43 privileged state values. The default student receives only
  live ray-traced stereo RGB, with two frames of history (`12 × 144 × 192`).
  Channels are previous left/right followed by current left/right. Selective
  resets replace both frames in the reset scene. The student receives neither
  tissue state, actual needle pose, nor absolute commanded pose.
- `--student-inputs stereo-command` enables the optional 17-value commanded-pose,
  previous-action and stage input. This variant can exploit the fixed task's
  commanded position, so it needs separate visual-ablation evidence.
- Tissue vertices and needle transforms update from accepted physical states.
  The eyes have distinct optical centers and real disparity. Recorded frames
  are never substituted for simulated observations.
- The default fixed 8 mm pair is a reproducible simulator target, distinct from
  the recorded episode's approximately 5.41 mm annotation pair.

The inspected source episode is
`/home/beer/Dev/MSc/SutureBot/data/tissue_3/2_needle_throw/20250428-215300-489212`.
Its four videos and one annotated entry/exit pair provide visual and geometric
references. The default training workflow uses live simulation and does not fit
the policies to that recording's actions or select its annotated pair. The
optional behavior-cloning initializer instead uses commands collected from the
geometric controller in Newton. The fixed target is not supplied as a changing
image goal, so the selected student is not a general user-clicked-point policy.

The default rig is a synthetic rectified pair. `--camera-source recording`
selects fitted native dVRK cameras, with consistent phantom coordinate mapping.
Those camera estimates are **not independently calibrated or rectified**. See
[data provenance and conventions](docs/DATA.md).

The default view samples the needle diameter at roughly two to three pixels.
See [camera sampling](docs/CAMERA_SAMPLING.md) for resolution, depth sensitivity
and full-trajectory image coverage. `--image-size WIDTH HEIGHT` and
`--camera-distance-scale SCALE` configure new students. Resuming or evaluating
a student restores its saved image settings and validates its numerical camera
calibration before loading weights.

Evaluate camera dependence with `suturebot-evaluate --controller student ...
--stereo-ablation blank` or `--stereo-ablation swap`, using the same checkpoint,
seed and stage as the normal evaluation. Both eyes being connected to the CNN
does not by itself establish learned stereo dependence.

```bash
uv run --locked --extra isaaclab suturebot-data --output outputs/recording.json
uv run --locked --extra isaaclab python scripts/render_stereo.py --recording-cameras
uv run --locked --extra isaaclab python -m newton_solver_suturebot.examples fem_dvrk
```

## Integration and checks

Native tasks are `Isaac-SutureBot-State-v0` and `Isaac-SutureBot-Stereo-v0`.
They use `DirectRLEnv`, the normal Newton manager lifecycle, and the standard
RSL-RL wrapper. `SutureSolverCfg.class_type` installs the custom manager, which
dispatches coupled physical workers and mirrors accepted states into Isaac Lab's
Newton model. See [integration details](docs/ISAACLAB_INTEGRATION.md).

```text
src/isaaclab_suturebot/
  physics.py       custom Newton manager and physical worker adapter
  tasks/           native env, configs, PPO/distillation models
  curriculum.py    accepted-event stages, rewards, observations
  rendering.py     deformable stereo ray tracing
  scaling.py       gate and reproducibility evidence
  train.py         teacher and student training
  evaluate.py      exact first-episode evaluation
  reference.py     finite-servo reachability reference
  data.py          recording, stereo, single annotation pair
third_party/newton-solver-suturebot/   physical solver Git submodule
```

```bash
uv run --locked --extra isaaclab ruff check src scripts tests
uv run --locked --extra isaaclab ruff format --check src scripts tests
SUTUREBOT_TEST_DEVICE=cuda:0 uv run --locked --extra isaaclab pytest -q
```

Tests cover live stereo geometry, world isolation, event/failure/reset semantics,
student input isolation, gate invalidation, source provenance, and real model
configuration compatibility. The submodule has its own physical unittest suite.

License: Apache-2.0. See [third-party notices](THIRD_PARTY_NOTICES).
