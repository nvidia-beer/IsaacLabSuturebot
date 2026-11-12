# Optional reference-informed initialization

`python -m isaaclab_suturebot.pretrain` provides an optional initialization for the
privileged state teacher. It collects finite Cartesian servo commands through the
actual MuJoCo/FEM workers, then fits the PPO actor and optionally its critic on CPU.
This is geometric-reference behavior cloning, with zero PPO updates. Demonstration
success and supervised loss do not establish learned-policy success.

The normal PPO training command remains independent of this module. A reference
initialization can help explore longer insertion/exit trajectories before PPO
fine-tuning, especially when the policy has rarely reached physical contact.

Collect a dataset after the eight-scene scaling prerequisite has passed:

```bash
python -m isaaclab_suturebot.pretrain --stage exit --dataset outputs/reference_exit.npz --collect-only
```

Collection defaults to eight simultaneous physical worlds and four episodes per
world. Free-air reset positions vary by up to 0.3 mm for contact stages and 0.7 mm
for approach. Override this with `--reset-position-noise` in metres. The gate binds
all physical solver settings while allowing reset randomness. Actions remain within
the actual servo limits; the collector never assigns the simulated needle to a
trajectory pose. Normal episode resets initialize poses using the source worker.

Each schema 2 transition stores the actual 43-dimensional teacher observation
before the action, clean bounded reference labels in `actions`, the actual solver
commands in `executed_actions`, reward, episode/world identifier, step number,
terminal flag and discounted return. The default clock reference has no action
noise, so both action arrays are identical. Legacy schema 1 datasets remain
loadable; their single action array describes both labels and execution.
Rewards and termination use the same
`TaskProgress` implementation as the native environment. The embedded JSON metadata
contains accepted physical interaction events and success/failure/time-limit outcomes
for every episode, target positions, noise/configuration, task/reference source hashes
and the validated physics gate. Returns are finite-horizon Monte Carlo estimates with
zero bootstrap at episode end, including time limits.

The NPZ file is self-contained and loads without Python pickle. Its adjacent JSON
file provides the same metadata for inspection. Collection records failures and time
limits as well as successes; fitting uses all stored transitions. Inspect the episode
outcomes before treating a dataset as a useful reference. No camera observations are
used during collection or teacher fitting, and their provenance is explicitly null.

Fit the teacher on CPU, then use its genuine PPO-compatible checkpoint for fine-tuning:

```bash
python -m isaaclab_suturebot.pretrain --dataset outputs/reference_exit.npz --fit-only --epochs 100 --output logs/reference_exit_bc
python -m isaaclab_suturebot.train --mode teacher --stage exit --checkpoint logs/reference_exit_bc/model_final.pt --output logs/exit_teacher
```

The supervised actor learns the clean bounded reference labels in `actions`.
Optional critic fitting uses the dataset's discounted returns; disable it with
`--no-critic-fit`. With noisy collection these returns describe the executed noisy
behavior, not the clean expert policy. The module uses
the installed teacher/critic architecture and actual PPO optimizer/save implementation.
The checkpoint contains populated actor, critic, normalizer and Adam state, and an
iteration counter of zero because no PPO rollout/update has occurred. `run.json`
records dataset hashes, collection provenance, fit losses and the explicit training
method. `--fit-only` does not create physics workers or require CUDA.

To test whether cloning relies on copying the previous action, add
`--mask-action-history` during fitting. This zeros only teacher-state columns
30–35 before actor/critic normalization and fitting, retaining the 43-value
network layout and original dataset. The checkpoint records
`teacher_action_history=false`, which training and evaluation restore for
`policy`, `critic`, and `teacher_state`. Student command/proprioceptive values
remain unchanged. Legacy checkpoints and ordinary training keep action history
enabled; an explicit incompatible checkpoint observation setting is rejected.
This is an ablation, not evidence of successful control in a physical rollout.

## Optional feedback and exploration

The default remains `--reference clock --action-noise-std 0`. The optional
`--reference feedback` selects the stateless geometric controller documented in
[FEEDBACK_REFERENCE.md](FEEDBACK_REFERENCE.md). Physically check it in eight
simultaneous worlds before treating its labels as useful demonstrations. CPU
tests do not establish contact stability or successful feedback control.

After that check, a collection with canonical starts and bounded exploration can
be requested explicitly:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.pretrain \
  --reference feedback --stage exit --num-envs 8 --episodes-per-env 4 \
  --reset-position-noise 0 --action-noise-std 0.02 --seed 42 \
  --dataset outputs/feedback_exit_exploration.npz --collect-only
```

`0.02` is an illustrative exploration setting, not a validated gain. Noise is
independent seeded Gaussian noise in normalized six-axis action units, applied
before clipping to `[-1, 1]`. Nonzero action noise requires the feedback reference;
the clock reference is not used to label off-trajectory recovery states.
Each label is the clean feedback action evaluated at the actual physical state.
Only the noisy clipped command reaches the solver and task. Observations store
the previous executed action, and rewards/returns use actual execution. Dataset
validation checks these history relationships across each episode and reset.

The schema 2 metadata records both action meanings, reference parameters, noise
seed, configuration and source hashes, including `feedback_reference.py`. The
collector never overwrites physical poses; exploration covers only states reached
by actual finite-action rollouts. Failures and timeouts remain in the dataset,
and no demonstration result is a learned-policy success claim.

Training logs emit one success/failure/timeout indicator per completed world.
RSL-RL 5.5 concatenates these vectors across termination batches before averaging,
so `success_rate`, `failure_rate`, and `timeout_rate` use the exact completed-episode
denominator within the logging window. Active worlds are omitted, and steps with
no completion produce an empty log. Separate completed-episode counts and finite
error sums/counts remain batch summaries. Evaluate the deterministic policy
separately; training rates describe its training rollouts. Loaded checkpoint
metadata also records the SHA-256 and filename of the exact selected weight file.

Evaluate the fine-tuned teacher with the ordinary evaluation command before
distillation. The stereo student still receives only its configured image history;
reference controls and privileged material state are never added to its observations.

CPU tests use clearly marked synthetic fixtures to verify finite/bounded data checks,
episode-separated returns, NPZ round trips, improved imitation loss and an actual PPO
checkpoint reload. They do not substitute for a physical demonstration collection or
a held-out learned-policy evaluation.

## Initial physical collection

The first exit dataset collected 32 successful episodes across eight worlds with
0.3 mm reset perturbations and 32 distinct initial positions. It contains 7,328
transitions, with 229 actions per episode, zero failures and zero time limits.
First-entry target errors ranged from 0.052615 to 0.052672 mm; target-exit errors
ranged from 0.034276 to 0.034291 mm. Collection took about 176 seconds under the
private MPS wrapper. These are geometric-reference outcomes in the illustrative
physical model, not learned-policy or real-world accuracy measurements.

The initial 100-epoch CPU fit reduced action MSE from 0.071466 to 0.00043795 in
about seven seconds. Its PPO-compatible checkpoint reloaded with identical MSE
and finite predictions. It records zero PPO updates and no learned-policy success
rate. The dataset is `outputs/reference_exit_demos.npz`; the initial fit is
`logs/reference_exit_bc/model_final.pt`. This initialization remains optional;
the standard PPO workflow is unchanged.

A separate 500-epoch fit at `logs/reference_exit_bc500/model_final.pt` reduced
overall action MSE to 0.00014257. The original checkpoint is preserved. Error
by zero-based episode step shows that initial recovery remains the difficult part:

| Episode steps | Samples | Action MSE, 100 epochs | Action MSE, 500 epochs | Per-transition action RMSE p95, 500 epochs |
| --- | ---: | ---: | ---: | ---: |
| 0–16 | 544 | 0.00551474 | 0.00165289 | 0.109453 |
| 17–200 | 5,888 | 0.00002479 | 0.00002213 | 0.005789 |
| Above 200 | 896 | 0.00007062 | 0.00001704 | 0.005274 |

These errors use normalized six-axis action labels on the fitting dataset.
`outputs/reference_exit_bc_comparison.json` includes additional percentiles,
clipped-action errors, physical increment errors and hashes of both checkpoints.
The 100-epoch checkpoint subsequently completed **0/8** exit episodes in a new
12-second physical evaluation: six never entered, and two entered without
reaching the exit. All eight timed out. See the
[raw evaluation](validation/reference_initialized_teacher_100.json). The
500-epoch fit has not established physical success either.
