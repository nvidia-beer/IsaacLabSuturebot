# Teacher action guidance during student training

Optional `--teacher-guidance WARMUP_UPDATES DECAY_UPDATES` lets the state teacher
guide physical actions while a stereo student learns its bounded action labels.
It is an assisted-training option, not a new student observation or an evaluated
policy result. It is disabled by default.

To start a fresh 192-update experiment:

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-train \
  --mode student --stage exit --iterations 192 --steps-per-env 32 \
  --checkpoint logs/exit_teacher_frozen32/model_final.pt \
  --student-initial-checkpoint logs/approach_stereo_192/model_final.pt \
  --teacher-guidance 32 64 --action-std 0.01 \
  --output logs/new_exit_stereo_guided
```

This command starts fresh optimizer and guidance progress, uses the selected
exit teacher, initializes only the stereo student's weights from the prior
approach policy, and sets student exploration standard deviation to 0.01.
Its camera contract and physics provenance must pass existing
validation. Choose another unused output name if this example was already run.
The command specifies a training configuration; it does not establish completed
training or learned visual exit control.

The coefficient is based on **completed distillation updates**, independent of
physical episode resets. Each rollout contains 32 vector steps across eight
worlds (256 transitions); the coefficient is constant throughout that rollout.

| Zero-based rollout/update index | Phase | Teacher coefficient |
| --- | --- | --- |
| 0–31 | 32 warmup updates | 1 |
| 32–95 | 64 linear-decay updates | `1 - (index - 32) / 64` |
| 96–191 | 96 pure-student updates | 0 |

The first decay rollout at index 32 still has coefficient 1; index 95 uses 1/64.
The remaining 96 rollouts use only the student's actions. The full planned run
contains 49,152 transitions, including 24,576 in the pure-student phase.
These counts assume all requested updates complete.

## Executed actions and learning targets

For teacher coefficient `a`, executed normalized servo increments are:

```text
action = a * clamp(teacher_action, -1, 1)
       + (1 - a) * clamp(sampled_student_action, -1, 1)
```

This is a continuous action blend shared by the worlds, not a probability of
selecting a teacher episode. The teacher action is deterministic; the student's
training action retains its configured exploration distribution. The ordinary
environment applies six Cartesian target increments through the finite-force
physical servo. Guidance never writes simulated needle or tissue poses.

The student always trains against the detached, bounded teacher action at the
state actually visited. The stored transition action reflects the guided
training action when guidance is active. Teacher weights and observation
normalization remain fixed under the installed distillation algorithm; the
student's weights are optimized during warmup as well as the later phases.
Reaching coefficient zero ends teacher **control assistance**, not teacher
supervision: the teacher still supplies training labels.

The default student receives only the two-frame stereo RGB history. Privileged
teacher state and teacher action are not concatenated into its inputs. The
explicit `stereo-command` comparison retains its documented command inputs;
guidance does not add any new input groups to either variant.

## Resume and evaluation

Guidance counts and current progress are saved in the checkpoint's
`teacher_guidance` payload, separately from the runner's iteration label. Resume
a student through `--checkpoint` **without** `--teacher-guidance` to restore that
progress. An explicit schedule on a primary student checkpoint is rejected so
the teacher warmup cannot silently restart while retaining the old optimizer.
A new schedule is allowed with a primary state-teacher checkpoint, including
the separate prior-student weight initialization shown above.

An explicit fresh schedule must leave at least one requested update after its
coefficient reaches zero. An intentionally short resume with the flag omitted
may finish before decay completes; it remains assisted training. Historical
checkpoints without guidance data keep ordinary unguided behavior. A saved
guidance coefficient describes training progress, not student success.

Student evaluation calls the ordinary student model directly through
`get_inference_policy`, bypassing the training algorithm's action blend. This
remains true even for an early checkpoint saved with a nonzero teacher
coefficient. The CPU regression exercises the actual installed runner with
only `stereo_rgb` present and makes any teacher call or guidance call fail.

**Assisted rollout success is not a student evaluation result.** Report learned
student success only from a separate `suturebot-evaluate --controller student`
run using the exact checkpoint, with no teacher control. Use matching normal,
blank-image and swapped-eye evaluations to examine visual dependence. Optional
[evaluation videos](EVALUATION_VIDEO.md) show the actual student policy images
and first-episode outcomes; they do not add guidance to evaluation.
Use [recorded training curves](TRAINING_CURVES.md) to inspect observed guidance
progress, losses, and rollout timing while the run is active.
