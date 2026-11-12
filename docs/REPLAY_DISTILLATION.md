# Optional expert/recent replay for stereo distillation

`ReplayTeacherDistillation` is an explicit alternative to ordinary on-policy
distillation. It trains the same feed-forward student from a broader set of
actual collected observations. It does not change the physics, teacher labels,
student inference inputs, or deterministic deployment policy.

The default configuration uses two CPU rings of 2,048 **world transitions**
each, not 2,048 vector steps. The expert ring receives transitions only while
the executed teacher-action coefficient is exactly one, and freezes permanently
as soon as that coefficient drops below one. The recent ring receives actual
current rollout transitions throughout training. Each of 32 optimization batches
samples 16 expert and 16 recent records uniformly with replacement, then shuffles
them. It does not replay the whole trajectory in temporal order: every sampled
observation already contains its full, originally captured stereo history.

Both rings contain only the student's selected observations: `stereo_rgb` and,
for the explicit command-input variant, `proprioception`. The privileged
teacher-state group is excluded. Clean deterministic teacher actions, clipped to
the environment's action bounds, are supervision labels rather than student
inputs. Separate provenance records retain environment and episode identifiers,
step within episode, reset flags, executed actions, guidance coefficient, and
the actual capture update. A teacher-state-dictionary hash identifies the model
that produced the labels.

Images are stored as CPU `uint8`, with an exact checked roundtrip through the
environment's float32 `uint8 / 255` conversion. Arbitrary floating-point images
are rejected rather than silently quantized. Temporal channel ordering and
already-reset history frames are preserved without reconstruction. Command
observations and teacher labels remain float32. Only sampled batches are copied
to the learner device. At 12×144×192 channels/pixels, the two default image rings
consume about 1.36 GB (1.27 GiB), plus small labels/provenance allocations.

The rings retain a finite window, so trajectory-phase coverage depends on their
capacity and the teacher-guided data actually collected. This method is intended
to prevent forgetting earlier/later teacher states when optimizing only the
latest 32 environment steps. It is not evidence that the resulting visual policy
will succeed without assistance; physical evaluation must establish that.

## Invocation and checkpoint semantics

The training CLI selects the new algorithm only with `--replay-distillation`.
The default algorithm remains unchanged. Use a primary teacher checkpoint,
optionally a prior student's weights, and a fresh teacher-guidance warmup:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.train \
  --mode student --stage exit --num-envs 8 \
  --checkpoint logs/exit_teacher_frozen32/model_final.pt \
  --student-initial-checkpoint logs/approach_stereo_192/model_final.pt \
  --teacher-guidance 32 64 --action-std 0.01 \
  --replay-distillation --iterations 192 \
  --output logs/exit_stereo_replay192
```

Constructor configuration names are `replay_expert_capacity=2048`,
`replay_recent_capacity=2048`, `replay_batches=32`, `replay_batch_size=32`, and
`replay_seed=42`. Batch size must be positive and even; sampling is always 50:50.
This implementation supports the existing feed-forward stereo/command student
on one learner device. A teacher-only collection phase is required; it fails
instead of silently replacing the expert half with recent data. The CLI rejects
omitted or zero teacher-guidance warmup before starting simulation workers.

Periodic model checkpoints contain weights, optimizer state, guidance metadata,
and a `replay_distillation` schema marker/configuration/count summary. The large
replay tensors are **not embedded**. There is currently no replay sidecar, so
full training resume is rejected rather than silently starting with empty
buffers. Training also rejects a replay checkpoint as the primary resumed
student when the replay flag is omitted. To start another experiment, explicitly
use a primary teacher plus `--student-initial-checkpoint` and a fresh guidance
schedule; this transfers student weights and leaves optimizer, iteration, and
replay history fresh. Normal selected-student inference and physical evaluation
need no replay buffers or privileged observations.

CPU tests use real RSL CNN/MLP models and verify expert early/late label sampling,
recent-ring overwrite, exact pixel and reset-history preservation, bounded
labels, teacher immutability, student gradients, schedule progression, input
isolation, and checkpoint/restart semantics. Their synthetic fixtures verify
implementation behavior, not physical task performance.
