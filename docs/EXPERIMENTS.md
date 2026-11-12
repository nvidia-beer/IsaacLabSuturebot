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

An earlier native eight-scene check passed with observation shape
`[8, 12, 72, 96]`: previous left/right RGB followed by current left/right RGB.
It exercised timeout resets through `DirectRLEnv`, the custom Newton manager,
and the normal RSL-RL wrapper. The [raw report](validation/native_two_frame_stereo.json)
records the actual camera intrinsics, transforms and measured left/right
pixel difference. Unit tests separately verify that selected resets cannot
carry images from the prior episode into the new history.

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
