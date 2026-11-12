# Optional student weight transfer between curriculum stages

A previously trained stereo student can initialize a new stage while learning
from that stage's separately selected state teacher. This option transfers
student weights only. It does not carry forward the previous student's teacher,
optimizer state, iteration counter, or success claim.

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.train \
  --mode student --stage exit --num-envs 8 --student-inputs stereo \
  --checkpoint logs/exit_teacher_frozen32/model_final.pt \
  --student-initial-checkpoint logs/approach_stereo_192/model_final.pt \
  --iterations 192 --output logs/new_exit_stereo_initialized
```

Use physically evaluated checkpoint filenames appropriate to the current run.
Choose another unused output name if this example was already run.
The example describes an available workflow, not a completed exit-student
training result. A prior approach policy can provide a useful initial visual
controller, but it has not thereby learned insertion or exit.

`--student-initial-checkpoint` requires student mode and a primary `--checkpoint`
containing a teacher for the requested stage. The prior student is validated at
its own recorded stage against current physics sources, assets, solver settings,
dependency versions, camera source, and student input contract. Ordinary resume
and evaluation rules still reject unrequested stage changes.

Image dimensions, history length, and camera distance are restored from the prior
student. The actual numerical stereo poses, intrinsics, distortion, channel order
and preprocessing must match that checkpoint after rendering initializes. Explicit
camera overrides remain subject to this comparison. Teacher action-history
masking comes exclusively from the new primary teacher, even if the prior
student's old teacher used a different mask.

The runner first loads the primary teacher, then strictly loads only the prior
student's model and observation normalizer. The new student optimizer remains
fresh and its iteration counter remains zero. Both checkpoint identities are
checked against their validated SHA-256 hashes around loading. Run metadata
records both source files, full source metadata, exact weight-file hashes, source
and destination stages, and the explicit weights-only semantics.

Without this flag, initialization and resume behavior are unchanged. The default
`--student-inputs stereo` supplies only left/right RGB image history to the CNN.
Privileged teacher features remain available solely for distillation labels;
this option adds no new student observations. Evaluate the resulting student in
the requested stage, including image ablations, before reporting task success.
