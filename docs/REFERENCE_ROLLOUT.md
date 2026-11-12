# Feedback labels on state-policy rollouts

Reference collection can optionally execute a mixture of the feedback controller
and a previously saved state teacher. This collects actual physical states that
the learned policy visits, including deviations from the nominal insertion arc.
It does not establish that those states are recoverable or that the policy has
learned recovery. Both options are explicit; ordinary reference collection and
fitting retain their existing defaults.

For example, from a fresh dataset path:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.pretrain \
  --collect-only --stage extract --reference feedback \
  --rollout-checkpoint logs/extract_bc_reset03_2000/model_final.pt \
  --reference-fraction 0.5 --cpu-threads 2 \
  --num-envs 8 --episodes-per-env 4 --episode-seconds 14 \
  --reset-position-noise 0.0003 --action-noise-std 0.02 --seed 42 \
  --dataset outputs/extract_feedback_policy_mixture.npz
```

This is an example command, not a reported successful physical collection. The
same options work in combined collection/fitting mode when `--collect-only` is
omitted. They are rejected with `--fit-only`, with a clock reference, or when
only one of `--rollout-checkpoint` and `--reference-fraction` is supplied.

For each accepted pre-action physical state, collection computes a clean action
from `FeedbackReferenceController` using the actual world-space snapshot. It
also feeds the recorded 43-dimensional state features to the loaded teacher,
restoring its action-history mask before the saved observation normalization.
Only the CPU actor runs; its parameters and normalization remain frozen, and
inference is deterministic. No critic, optimizer, stereo renderer, teacher
guidance schedule, or additional physical world is created for this policy.

The executed command is:

```text
clip(fraction * clean_feedback_action
     + (1 - fraction) * deterministic_actor_mean
     + seeded_Gaussian_noise, -1, 1)
```

Actor means are blended before the final clipping, without intermediate policy
clipping. A fraction of one executes the existing reference/noise rule; zero
executes the deterministic policy/noise rule while still labeling every recorded
state with the feedback controller. The explicit noise uses the existing seeded
NumPy generator. Pose initialization occurs only through the existing reset
path; collection does not move poses to create examples.

Before starting physical workers, the collector checks that the checkpoint is a
feed-forward state teacher for exactly the requested stage, solver sources,
physical configuration, assets, and dependency versions. It restores the saved
MLP architecture and normalizer with strict weight loading and requires the
actor's `policy` observation group. Contradictory observation-mask metadata,
nonfinite weights, incompatible stages, and student checkpoints are rejected.
Checkpoint bytes are checked against their validated SHA256 before and after
loading and again after collection.

Schema 2 keeps its existing arrays: `actions` contains clean feedback fitting
labels; `executed_actions` contains the commands actually passed to physics.
Rewards and returns use the executed commands. Raw stored state columns 30:36
contain the previous executed command, even when this particular rollout policy
masks those columns. The `rollout_mixture` metadata records the exact checkpoint
hash, mask, fraction, CPU inference, and command formula. A noiseless mixed
dataset may differ from its labels only with this validated provenance block;
ordinary noiseless datasets still require exact equality. Fitting remains a
separate explicit observation-mask choice.

The collector prints compact cumulative progress every 60 vector steps and on
new episode outcomes: actual stored transitions, completed episodes, successful
episodes, target count, and elapsed wall time. Mixed-collection success is
reference-assisted collection evidence, not unassisted learned-policy success.
Failures and timeouts remain in the dataset with their actual terminal records.

CPU tests cover blend/noise/clipping order, unchanged labels, strict checkpoint
and mask restoration, frozen statistics, pre-worker rejection, reset history,
schema provenance, and progress counts. A CPU forward pass using the actual
`extract_bc_reset03_2000/model_final.pt` checkpoint (SHA256
`06e0e1eb7dff6d42b160f4db0d4f52b54a65a35e899356b45200ae43af1d85f1`)
also produced finite bounded mixed commands on 65 previously recorded physical
states. This check did not run new physics or evaluate task success.
