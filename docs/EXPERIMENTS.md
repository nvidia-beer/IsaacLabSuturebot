# Local training and evaluation

Runs on 12 November 2026 used the GB10, eight physical scenes, the committed
solver submodule and a private CUDA MPS daemon. The eight-scene scaling gate
passed before any curriculum training. These are simulator experiments on one
fixed entry/exit pair, not real-robot results.

## State PPO approach teacher

`logs/approach_teacher/model_125.pt` is the selected checkpoint from a PPO run
with 32 transitions per environment per update. Its zero-based checkpoint index
corresponds to 126 updates and 32,256 collected transitions. The originally
requested 256-update run was stopped after this saved checkpoint to evaluate it.
The adjacent `run.json` remains marked incomplete for that original request.

Fresh-seed evaluation (`seed=123`, training seed 42) completed **8/8 approach
episodes**, in 11–21 control steps per scene. There were no task failures or
timeouts. Every scene started with an independent free-air translation
perturbation up to 0.7 mm per axis. Success requires recovering the canonical
pre-entry position within 0.2 mm and orientation within 0.15 rad, with linear
speed below 10 mm/s. This criterion does not require a settled dwell interval.
No tissue entry is required or claimed by this result.

The raw [evaluation report](validation/teacher_approach_125.json) includes each
episode, the seed, checkpoint identity and full runtime configuration. Reproduce:

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
  --controller teacher --stage approach \
  --checkpoint logs/approach_teacher/model_125.pt \
  --output outputs/teacher_approach_125.json
```

Checkpoints and TensorBoard events remain in the ignored local `logs/` tree.
Validation JSON and small preview images are tracked in Git; model weights are
not embedded in repository history.

## Temporal stereo integration

The current native eight-scene check passed with observation shape
`[8, 12, 144, 192]`: previous left/right RGB followed by current left/right RGB.
It exercised eight control steps and timeout resets through `DirectRLEnv` and
`NewtonSutureManager`. The [raw report](validation/native_stereo_192.json)
records the actual camera intrinsics, transforms, distance scale 0.65, and mean
left/right pixel difference of 12.16285 levels. The
[192×144 preview](media/stereo_eight_scenes_192.png) contains all eight pairs.
The earlier [96×72 report](validation/native_two_frame_stereo.json) is retained
as historical evidence. Unit tests separately verify that selected resets
cannot carry images from the prior episode into the new history. The training
and evaluation runs below exercise the RSL-RL integration.

## Geometric extraction reference

A fresh 840-step run completed physical needle extraction in **8/8 scenes** with
the strict full-shaft clearance criterion. All scenes first succeeded at step
700 (11.6667 seconds), with a conservative online clearance bound of 0.03211 mm.
The final state at 14 seconds had zero engaged track and a direct whole-capsule
clearance bound of at least 0.867072 mm against the full deformed pad. No scene
failed; fixed vertices were unchanged and the minimum tetrahedral volume ratio
was 0.999984974. The final-state archive hash and embedded metadata match the
recording report.

The [video](media/reference_extraction_certified.mp4),
[full physical trace](validation/reference_extraction_certified.json), and
[independent CPU certificate](validation/reference_extraction_certified_clearance.json)
are geometric-reference evidence, not learned extraction. The recording uses
finite six-dimensional servo actions; the physical solver determines the motion.
The earlier recording's step-672 status-only success is superseded by this new
criterion. [Artifact hashes](validation/extraction_certified_artifacts.json)
bind the saved video, reports, previews, final archive, and task implementation.

## Stereo approach student

`logs/approach_stereo_192/model_final.pt` completed 128 distillation updates
(32,768 transitions) using the PPO approach teacher above. It receives only
two consecutive left/right RGB pairs at 192×144 per eye. It has no commanded
pose, joint state, tissue state or privileged needle pose input. The synthetic
camera distance scale is 0.65; the checkpoint records the numerical camera
calibration and channel ordering.

All three evaluations use the same checkpoint, seed 123, eight independent
0.7 mm free-air reset perturbations and ordinary approach criteria:

| Camera input | Successful first episodes | Outcome |
| --- | ---: | --- |
| [Normal stereo](validation/approach_stereo_192_none.json) | **8/8** | 13–22 control steps; no failures or timeouts |
| [Both images blank](validation/approach_stereo_192_blank.json) | **0/8** | Eight failures, all with an accepted tissue entry |
| [Left/right swapped](validation/approach_stereo_192_swap.json) | **0/8** | Eight failures; no successful approaches |

These results demonstrate sensitivity to the images and eye ordering in this
fixed synthetic scene. They do not by themselves prove metric stereo depth
estimation, generalization to new geometry or cameras, or real-world transfer.
Approach success is not insertion/exit success. The full reports retain exact
checkpoint SHA-256, calibration, physical runtime, seed and per-world outcomes.

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
  --controller student --stage approach \
  --checkpoint logs/approach_stereo_192/model_final.pt \
  --output outputs/approach_stereo_192_none.json
# Repeat with --stereo-ablation blank or --stereo-ablation swap and new outputs.
```

A fresh [recorded evaluation](validation/approach_stereo_video.json) of the same
student again completed 8/8 approaches in 13–22 steps, with no failures or timeouts.
It took 34.21 seconds including launch, video encoding and cleanup. The
[learned-policy video](media/approach_stereo_evaluation.mp4) displays the actual
current left/right policy inputs for all eight worlds: 11 sampled frames at
30 fps, or 0.367 seconds of playback, followed by a two-second outcome slate.
It is deliberately short because approach completes in at most 22 control steps.
Completed panes retain their last sampled pre-action view, not a terminal render.
This clip demonstrates learned approach only; it does not depict learned
insertion, exit or extraction.

## Learned entry/exit teacher initialized from feedback

`logs/feedback_exit_bc_weighted/model_final.pt` completed **8/8 physical exit
episodes** using its deterministic learned actor. Every world accepted the first
entry at control step 60 and the target exit at step 227 (3.7833 simulated seconds).
There were no failures or timeouts. Entry errors ranged from 49.415–49.492 µm and
exit errors from 26.472–26.624 µm, measured against the configured simulator pair.
These are simulator event-position errors, not real-world accuracy measurements.

This checkpoint has **zero PPO updates**. Its 500-epoch CPU behavior-cloning fit
used 7,149 actual physical transitions from 32 feedback-reference episodes, with
canonical resets and normalized Gaussian action noise of standard deviation 0.02.
The collection completed 31 episodes successfully and retained one failed episode.
Fitting masks previous actions, weights the first 30 steps by 10, and applies
actor-only velocity dropout with probability 0.5. The critic uses the original
recorded observations and returns. Final ordinary action MSE was 0.00013652;
the first-30-step MSE was 0.00014524. The physical evaluation, rather than these
training losses, establishes this checkpoint's canonical control result.

The eight evaluation worlds all started at the **same canonical pose**. Seed 123
does not introduce contact-stage pose variation when reset noise is zero. This
is repeated execution across eight physical workers, not eight independent
geometries or evidence of randomized-start generalization. No camera input,
reference controller or reference commands are supplied to the learned teacher
during evaluation. It receives the privileged 43-value state.

The [evaluation](validation/feedback_exit_bc_weighted.json),
[fit metadata](validation/feedback_exit_bc_weighted_fit.json), and
[artifact hashes](validation/feedback_exit_bc_weighted_artifacts.json) identify
the exact checkpoint and data. A [CPU trace audit](validation/feedback_exit_bc_weighted_trace_analysis.json)
checks all 1,816 first-episode transitions. Measured arc progress never moved
backwards; median advance was 49.65 µm per control step. Maximum off-arc position
and orientation errors were 12.66 µm and 0.686 mrad. The largest servo position
lag was 7.54 µm. Offline feedback recovery gates remained fully open throughout,
so this run did not exercise large-error recovery. The
[synthetic CPU probes](validation/feedback_exit_bc_weighted_cpu_diagnosis.json)
still show weak responses to isolated command-orientation perturbations; those
probes are diagnostic counterfactuals, not physical rollouts.

![Actual learned rollout and physical reference demonstrations](media/feedback_exit_bc_weighted_trace.png)

The plot averages eight learned worlds and the available demonstration episodes
at each control step. Recorded poses are from immediately before each action;
event metrics are from after the step. The terminal physical pose is therefore
not part of the saved pre-action trace. See [reference initialization](REFERENCE_INITIALIZATION.md)
for collection, fit and evaluation commands. Subsequent PPO evaluation is reported
below. A stereo exit student requires its own physical evaluation.

## PPO fine-tuning of the exit teacher

The selected `logs/exit_teacher_feedback/model_25.pt` completed **8/8 canonical
exit episodes** after **26 PPO updates and 6,656 PPO transitions** from the BC
initialization above. The checkpoint's saved iteration index is zero-based 25.
Every world accepted its first entry at step 37; seven reached the target exit
at step 230 and one at step 231. There were no failures or timeouts.

This preserves task completion but does **not** demonstrate an improvement over
the BC initializer. Both evaluations use eight copies of the same canonical start:

| Deterministic teacher | First-entry error | Target-exit error | Exit control step |
| --- | ---: | ---: | ---: |
| BC, zero PPO updates | 0.049415–0.049492 mm | 0.026472–0.026624 mm | 227 |
| Selected PPO, 26 updates | 0.705803–0.705944 mm | 0.525497–0.535468 mm | 230–231 |

The PPO errors remain below the configured 1 mm event-position tolerance, while
being larger than the BC errors. The
[actual trace comparison](validation/exit_teacher_25_trace_analysis.json) also
shows a broader trajectory: maximum measured/commanded position error relative
to the original reference arc was 2.070 mm, compared with 0.01266 mm for BC.
Maximum off-arc orientation error was 38.0 mrad versus 0.686 mrad. The recorded
peak deformation diagnostic was 0.481 mm versus 0.177 mm, and the interface-force
diagnostic reached 0.0326 N versus 0.00336 N. These are simulator diagnostics;
they do not establish real-tissue safety or a calibrated damage measure. The
success criterion checks the target events and does not require reproducing the
reference arc or minimizing those diagnostics.

![BC and selected PPO teacher physical traces](media/exit_teacher_25_comparison.png)

The original run requested 128 updates and was interrupted after 29 logged
updates (indices 0–28). Its preserved
[training metadata](validation/exit_teacher_feedback_interrupted_run.json) is
correctly marked incomplete. `model_interrupted.pt` was saved for recovery;
`model_25.pt` is the distinct checkpoint evaluated and selected here. The
[raw evaluation](validation/exit_teacher_25.json) and
[artifact manifest](validation/exit_teacher_25_artifacts.json) record the exact
selected SHA-256 and both saved model identities.

At training iteration 24, collecting 32 steps per world took 298.093 seconds;
the corresponding optimizer update took 0.056 seconds. The archived performance
events establish a collection slowdown but not its cause. The evaluation trace
contains 1,841 first-episode control transitions and seven later frozen-action
worker transitions while the final world finished. It does not contain adaptive
solver-step counts or solver timing counters, so those cannot be reconstructed
from the saved poses. This run is not evidence of sustained training throughput.

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller teacher --stage exit \
  --checkpoint logs/exit_teacher_feedback/model_25.pt \
  --output outputs/exit_teacher_25.json \
  --trace-output outputs/exit_teacher_25_trace.npz
```

## Interpretation limits

An optional geometric-reference behavior-cloning initializer collected 32/32
successful physical entry/exit demonstrations across eight scenes. Its first
100-epoch fit reduced action training MSE from 0.0715 to 0.000438, but a separate
closed-loop evaluation completed **0/8 exit episodes**: six never entered tissue
and two entered without reaching the exit before the 12-second time limit.
The [failed evaluation](validation/reference_initialized_teacher_100.json) is
retained. These weights have zero PPO updates and are not a trained PPO teacher.
Low imitation loss alone did not establish usable control.

Masking the previous-action features and fitting for 300 epochs reduced training
MSE to 0.000173 but also completed **0/8** exit episodes. All eight timed out
without entering tissue. The [masked initializer evaluation](validation/reference_exit_bc_masked.json)
is retained; removing that shortcut alone did not solve closed-loop control.

Later stages currently start at the same canonical pre-entry pose. Different
random seeds alone do not establish geometric robustness for those stages.
Task completion establishes a valid first entry followed by the target exit;
intermediate wound-gap crossings are permitted. It does not certify minimum
tissue damage or prohibit every possible extra off-path puncture.

The physical training scene has a held curved needle and deformable tissue.
The prepared scene loaded by `fem_dvrk` replays measured rigid-body poses; that
replay's imported 14 bodies and zero joints describe the recording scene, not
every bundled asset. The separate original `suturebot_rig.usda` imports 18 bodies
and 18 joints, including two driven PSM chains. The [CPU actuation diagnostic](ARTICULATION.md)
verifies finite joint motion and RCM constraints in that original rig. It does
not attach its free needle or combine the arm with puncture physics. Pickup,
bimanual handoff, articulated arm control, trailing thread and knot tying are
outside the implemented training backend.
