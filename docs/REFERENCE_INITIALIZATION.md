# Optional reference-informed initialization

`uv run --locked --extra isaaclab python -m isaaclab_suturebot.pretrain` provides an optional initialization for the
privileged state teacher. It collects finite Cartesian servo commands through the
actual MuJoCo/FEM workers, then fits the PPO actor and optionally its critic on CPU.
This is geometric-reference behavior cloning, with zero PPO updates. Demonstration
success and supervised loss do not establish learned-policy success.

The normal PPO training command remains independent of this module. A reference
initialization can help explore longer insertion/exit trajectories before PPO
fine-tuning, especially when the policy has rarely reached physical contact.

Collect a dataset after the eight-scene scaling prerequisite has passed:

```bash
uv run --locked --extra isaaclab python -m isaaclab_suturebot.pretrain --stage exit --dataset outputs/new_reference_exit.npz --collect-only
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

New collections also save each episode's post-action `terminal_evidence` before
reset: extraction clearance bound, linear and angular speed, engaged length and
status. The top-level `extraction_success_requirements` describes the actual
extract-stage limits. Linear speed must be below 10 mm/s; there is no angular-speed
limit or dwell requirement. Unavailable/nonfinite measurements are JSON `null`.
These additive metadata fields do not change dataset arrays, task termination or
legacy schema 1/2 loading. See [EXTRACTION_CLEARANCE.md](EXTRACTION_CLEARANCE.md).

The NPZ file is self-contained and loads without Python pickle. Its adjacent JSON
file provides the same metadata for inspection. Collection records failures and time
limits as well as successes; fitting uses all stored transitions. Inspect the episode
outcomes before treating a dataset as a useful reference. No camera observations are
used during collection or teacher fitting, and their provenance is explicitly null.

Fit the teacher on CPU, then use its genuine PPO-compatible checkpoint for fine-tuning:

```bash
uv run --locked --extra isaaclab python -m isaaclab_suturebot.pretrain --dataset outputs/new_reference_exit.npz --fit-only --epochs 100 --output logs/new_reference_exit_bc
uv run --locked --extra isaaclab python -m isaaclab_suturebot.train --mode teacher --stage exit --checkpoint logs/new_reference_exit_bc/model_final.pt --output logs/new_exit_teacher
```

Use fresh paths for each experiment. Collection rejects an existing NPZ **or**
its adjacent JSON before starting workers. Dataset saving repeats that check and
creates both files exclusively. Fitting rejects an output directory containing
`run.json` or any `.pt` file before loading data or optimizing; the combined
collection/fitting command checks its fit output before collecting. Existing
datasets and selected checkpoints are never replaced by these commands.

The supervised actor learns the clean bounded reference labels in `actions`.
Optional critic fitting uses the dataset's discounted returns; disable it with
`--no-critic-fit`. With noisy collection these returns describe the executed noisy
behavior, not the clean expert policy. The module uses
the installed teacher/critic architecture and actual PPO optimizer/save implementation.
The checkpoint contains populated actor, critic, normalizer and Adam state, and an
iteration counter of zero because no PPO rollout/update has occurred. `run.json`
records dataset hashes, collection provenance, fit losses and the explicit training
method. `--fit-only` does not create physics workers or require CUDA.

Optional early-episode weighting addresses the imbalance between a short initial
recovery and many steady insertion actions:

```bash
uv run --locked --extra isaaclab python -m isaaclab_suturebot.pretrain --fit-only \
  --dataset outputs/new_feedback_exit_exploration.npz --output logs/new_feedback_exit_bc \
  --initial-steps 30 --initial-weight 10
```

Each actual recorded transition with zero-based episode `steps < initial_steps`
receives the specified actor-loss weight; other transitions have weight one. The
six-axis squared errors are averaged per transition, multiplied by these weights,
then divided by the batch's sum of weights. This does not synthesize observations,
alter labels or returns, or weight the critic loss. The default
`--initial-weight 1` preserves the ordinary actor MSE objective exactly;
`--initial-steps 0` also disables weighting. Increasing a weight is an optional
fitting choice and does not establish successful physical control.

Checkpoint metadata retains ordinary full-dataset `bc_action_mse_before/after`
and adds weighted, initial and remaining action MSE, partition counts, and both
weighting parameters. An empty partition has JSON `null` error. Epoch history
reports ordinary and weighted actor losses separately; these are averages over
the successive optimizer batches. `fitting_source_sha256` hashes the fitting
module and teacher architecture configuration independently of the original
collection's `task_reference_source_sha256`. Collection provenance remains intact
when fitting code changes after a physical dataset was recorded.

For schema 2 feedback demonstrations, `--velocity-dropout-probability 0.5` also
provides an optional actor-only observation augmentation. It zeros raw velocity
columns 7–12 in half the fitting examples on average, retains their feedback
labels, and leaves critic observations/targets unchanged. These modified actor
inputs are synthetic observations, not additional physical transitions. See
[BC_AUGMENTATION.md](BC_AUGMENTATION.md) for the assumption and limitations.
The default probability is zero. Final full-dataset and partitioned MSE still use
unaltered recorded states after the checkpoint's observation mask; epoch actor
losses instead describe the actual augmented fitting inputs. The helper's source
hash is included in `fitting_source_sha256`.

`--initial-action-std 0.05` optionally sets the checkpoint's initial stochastic
PPO exploration standard deviation. The default remains `0.2`, and accepted
values for this fitting option lie within `[0.05, 0.3]`. This changes the saved
Gaussian exploration parameter, not the deterministic actor means, fitting
labels or physical action limits. PPO may subsequently learn that parameter.
The separate training option [`--action-std`](TRAINING_OPTIONS.md) can explicitly
lower exploration and its clamp minimum after loading, including to `0.01`.
It does not guarantee that exploratory physical rollouts remain stable.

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
  --dataset outputs/new_feedback_exit_exploration.npz --collect-only
```

`0.02` is the setting used by the local collection reported below; it is not a
general stability guarantee. Noise is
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

## Feedback initialization with measured learned-policy success

A separate feedback collection used canonical starts, eight worlds, four episodes
per world, and action-noise standard deviation 0.02. It recorded 7,149 physical
transitions: **31/32 successful demonstrations**, one failed episode and no timeouts.
The failed episode remains in fitting. The
[collection metadata](validation/feedback_exit_noise002_collection.json) records
the actual source/configuration and events. This differs from the older clock
dataset above. The following commands are a **historical transcript**, naming
the original dataset and selected checkpoint. To repeat the experiment, replace
all dataset, checkpoint-output and evaluation-output paths with fresh names;
existing collection and fit outputs are protected:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.pretrain \
  --reference feedback --stage exit --num-envs 8 --episodes-per-env 4 \
  --reset-position-noise 0 --action-noise-std 0.02 --seed 42 \
  --dataset outputs/feedback_exit_noise002.npz --collect-only

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m isaaclab_suturebot.pretrain --fit-only \
  --dataset outputs/feedback_exit_noise002.npz \
  --output logs/feedback_exit_bc_weighted --epochs 500 --mask-action-history \
  --initial-steps 30 --initial-weight 10 --velocity-dropout-probability 0.5 \
  --initial-action-std 0.05

scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller teacher --stage exit \
  --checkpoint logs/feedback_exit_bc_weighted/model_final.pt \
  --output outputs/feedback_exit_bc_weighted.json \
  --trace-output outputs/feedback_exit_bc_weighted_trace.npz
```

This learned checkpoint completed **8/8 canonical exit episodes**, each in 227
control steps. The first entry occurred at step 60. Target errors were
49.415–49.492 µm at first entry and 26.472–26.624 µm at the exit. Evaluation ran
the deterministic MLP directly through the physical simulation; it did not use
feedback-reference commands. It is a successful learned behavior-cloning teacher
with **zero PPO updates**, not a PPO-trained teacher. The full
[evaluation report](validation/feedback_exit_bc_weighted.json) and
[fit metadata](validation/feedback_exit_bc_weighted_fit.json) bind this result to
its exact checkpoint. Eight identical canonical starts establish repeatability
across workers; disturbed starts and new geometry remain untested.

The 500-epoch fit took 101.1 seconds on CPU and reached ordinary action MSE
0.00013652, first-30-step MSE 0.00014524, and later MSE 0.00013517. Actor-only
velocity augmentation, early-step weights and feedback exploration all changed
relative to the failed clock fits. This experiment does not isolate their
individual causal contributions. The default workflow remains ordinary PPO;
reference initialization and these fitting settings are optional.

Run the CPU preflight and trace comparison without starting physics workers:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/diagnose_reference_bc.py \
  --dataset outputs/feedback_exit_noise002.npz \
  --checkpoint logs/feedback_exit_bc_weighted/model_final.pt \
  --feedback-report outputs/feedback_exit_canonical.json \
  --output outputs/feedback_exit_bc_weighted_cpu_diagnosis.json

CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/analyze_feedback_trace.py \
  --trace outputs/feedback_exit_bc_weighted_trace.npz \
  --dataset outputs/feedback_exit_noise002.npz \
  --feedback-report outputs/feedback_exit_canonical.json \
  --output outputs/feedback_exit_bc_weighted_trace_analysis.json \
  --plot outputs/feedback_exit_bc_weighted_trace.png
```

The first script reports synthetic pose/velocity counterfactuals, including
±0.2 mrad commanded-orientation probes; it does not simulate a closed loop or
declare success. Its optional `--find-fixed-point` searches a synthetic ideal-servo
model only. The second script audits actual physical trajectories and evaluates
the reference offline for comparison. The learned rollout stayed below 12.66 µm
off-arc position error and 0.686 mrad orientation error, without triggering the
reference's recovery gates. Small command-orientation recovery was weak in the
synthetic preflight, so the canonical success does not demonstrate disturbance
rejection. [Trace analysis](validation/feedback_exit_bc_weighted_trace_analysis.json)
and [waveforms](media/feedback_exit_bc_weighted_trace.png) retain these limits.

## Evaluated PPO fine-tuning checkpoint

The local teacher fine-tuning run started from the successful BC checkpoint:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.train \
  --mode teacher --stage exit --num-envs 8 --iterations 128 --steps-per-env 32 \
  --checkpoint logs/feedback_exit_bc_weighted/model_final.pt \
  --output logs/exit_teacher_feedback
```

The 128-update request was interrupted after 29 logged updates, with both periodic
and interruption checkpoints retained. It was not a completed 128-update run.
The selected periodic `model_25.pt` has completed 26 PPO updates, corresponding
to 6,656 physical rollout transitions (26 × 32 × 8). Its zero-based saved iteration
index is 25. The selected checkpoint is separate from the later
`model_interrupted.pt`; evaluation and downstream distillation must name the
intended file explicitly.

The selected teacher completed **8/8 canonical exit episodes** in 230–231 steps,
with no failures or timeouts. Entry errors were 0.705803–0.705944 mm and exit errors
0.525497–0.535468 mm, within the configured 1 mm tolerance. Both target errors were
larger than the BC initializer's, and the trace shows larger deviations from
the original arc and larger deformation/force diagnostics. Thus this checkpoint
establishes successful task execution after PPO fine-tuning, **not an improvement
over BC**, minimum tissue damage, or robustness to disturbed starts. The
[evaluation](validation/exit_teacher_25.json),
[interrupted training provenance](validation/exit_teacher_feedback_interrupted_run.json),
[trace comparison](validation/exit_teacher_25_trace_analysis.json), and
[exact artifact hashes](validation/exit_teacher_25_artifacts.json) preserve the
distinction between initializer, selected checkpoint and interrupted run.

One 32-step-per-world training collection took 298.093 seconds, with a 0.056-second
optimizer update. The available saved states do not identify the cause or count
adaptive/internal solver iterations; no sustained training-speed claim is made.
The full comparison and reproduction command appear in [EXPERIMENTS.md](EXPERIMENTS.md).
Stereo distillation remains a separate training and physical evaluation step.
