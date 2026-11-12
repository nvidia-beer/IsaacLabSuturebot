# Exit-teacher normalization audit

This CPU audit swaps only the actor's four `obs_normalizer` buffers between the
successful feedback-initialized BC checkpoint and the subsequently evaluated
PPO checkpoint 25. It evaluates all four combinations on the same 7,149 recorded
physical states, with the same masked action-history contract. These are
counterfactual action predictions on recorded states, not new physical rollouts
or success-rate measurements.

| Actor weights | Observation statistics | Action MSE against recorded feedback | MSE in first 30 steps |
| --- | --- | ---: | ---: |
| BC | BC | 0.0001365 | 0.0001452 |
| BC | PPO 25 | 0.0141664 | 0.0249475 |
| PPO 25 | BC | 0.0022051 | 0.0011738 |
| PPO 25 | PPO 25 | 0.0223782 | 0.0388342 |

The observation count grew from 7,149 to 13,805: 6,656 further states, corresponding
to 26 updates of eight environments with 32 steps each. Tip-to-entry height's
running standard deviation grew from approximately 0.485 mm to 7.60 mm. The
canonical initial action's forward phase increment changed from 0.0002865 rad
for BC to 0.0046797 rad for PPO 25. Keeping BC weights but swapping in PPO
statistics produces 0.0050124 rad; keeping BC statistics but swapping in PPO
weights produces 0.00004857 rad.

A symmetric two-order decomposition attributes 78.65% of the observed action
change's projection to the normalizer change across these recorded states,
and 87.50% in the first 30 steps. This is an algebraic output decomposition,
not a causal fraction of physical path error. Nonlinear interaction is split
equally between the two possible swap orders; projection fractions can be
negative or exceed one. All four predicted action sets stayed within the
action clipping bounds on this dataset.

The pinned RSL implementation calls `actor.update_normalization(obs)` and
`critic.update_normalization(obs)` at the end of `PPO.update()`, after all
optimization minibatches and KL-based learning-rate adaptation. This changes
the policy's input transformation outside those KL checks. The optional
[freeze setting](TRAINING_OPTIONS.md) keeps fitted actor and critic statistics
fixed while their ordinary PPO gradients and optimizer updates continue. Its
physical effect must be evaluated with a newly trained checkpoint.

## Archived evidence and identities

The [full numerical report](validation/normalizer_drift_audit.json),
[original CPU script](validation/normalizer_drift_audit.py.txt), and
[archive manifest](validation/normalizer_drift_audit_provenance.json) preserve
the exact audit and input identities. The script is archived unchanged,
including the original local repository and `/tmp` output paths. To repeat it
with those existing local inputs, run from the repository:

```bash
.venv/bin/python docs/validation/normalizer_drift_audit.py.txt
```

It reads the following existing artifacts and writes
`/tmp/normalizer_drift_audit.json`. It does not initialize simulation or CUDA.

| Artifact | SHA-256 |
| --- | --- |
| `logs/feedback_exit_bc_weighted/model_final.pt` | `aefe4779926df83d77ca4fd7f4fd3696e3f3773dc007e6e01c24226c877366b6` |
| `logs/exit_teacher_feedback/model_25.pt` | `654ee3e7ae0559257fae8c310b4c832fa7f0b85a1a4a834e118b05d857067c35` |
| `outputs/feedback_exit_noise002.npz` | `927830afe4042c47e6f195274642f1052d76fa85e1f2477b9b8562b5a1988d5b` |

The manifest additionally hashes the canonical reference report used for the
insertion axis, the archived report and script, and the installed RSL PPO and
normalizer source files inspected for the update ordering. Archive creation
does not retroactively establish hashes of every project source file at the
earlier audit execution time.

## Completed 32-update run with frozen statistics

`logs/exit_teacher_frozen32/model_final.pt` has SHA-256
`a2922fd05247a3f9d0255631794a163d7669af41dec516f9c463757ee8957ca3`.
The [completed-run CPU audit](validation/exit_teacher_frozen32_audit.json)
compares the actual saved actor **and critic** with the BC initializer. All four
normalization buffers in each model are identical by dtype, shape, and raw
bytes; both sample counts remain 7,149. Actor mean-network and critic
value-network weights changed, confirming that freezing statistics did not
freeze optimization.

Training metadata, checkpoint iteration index, and every logged step count
agree: 32 updates, indexed 0–31, with eight scenes and 32 steps per scene per
update, for 8,192 transitions. Wall time was 491.43 seconds, or 16.67 aggregate
transitions per second including initialization and episode resets. The saved
optimizer rate is `1e-5` with fixed scheduling. This run preceded the exploration
override: its effective standard deviation stayed at the original `0.05` lower
clamp, although the learned raw parameters are slightly below that limit.

| Checkpoint | Recorded-state action MSE | First-30-step action MSE | Synthetic canonical phase increment |
| --- | ---: | ---: | ---: |
| BC initializer | 0.0001365 | 0.0001452 | 0.0002865 rad |
| Frozen-normalization PPO, 32 updates | 0.0007165 | 0.0021848 | 0.0016174 rad |

With identical observation buffers, these deterministic prediction changes come
from trained actor weights. All sampled initial-arc synthetic probes still
command forward progress, as do all before-entry recorded states after zeroing
all velocity features. The increased initial action shows that normalization
freezing does not prevent PPO from changing the approach speed through ordinary
weight updates. The earlier unfrozen PPO checkpoint and this run have different
optimization settings and trajectories; their MSE comparison is not a controlled
physical ablation. Physical checkpoint evaluation is separate from this CPU
audit, which does not report a success rate.

The separate [physical evaluation](validation/exit_teacher_frozen32.json)
subsequently recorded 8/8 successes from the canonical initial pose, each after
205 steps. Its [trace analysis](validation/exit_teacher_frozen32_trace_analysis.json)
is independent evidence of the executed trajectories; these repeated canonical
starts do not establish robustness to disturbed initial states.

The [frozen checkpoint preflight](validation/exit_teacher_frozen32_preflight.json)
and [initializer preflight](validation/exit_bc_initializer_preflight.json)
contain the full synthetic probes. Reproduce the checkpoint/count audit and
preflight from the repository, without launching physics workers:

```bash
.venv/bin/python docs/validation/audit_frozen32.py.txt \
  --repository . --output outputs/exit_teacher_frozen32_audit.json
.venv/bin/python scripts/diagnose_reference_bc.py \
  --dataset outputs/feedback_exit_noise002.npz \
  --checkpoint logs/exit_teacher_frozen32/model_final.pt \
  --feedback-report outputs/feedback_exit_canonical.json \
  --output outputs/exit_teacher_frozen32_preflight.json
```

## Extraction PPO checkpoint: fixed statistics and incomplete evaluation

The separate `logs/extract_teacher_frozen32/model_final.pt` starts from the
validated canonical extraction BC2000 model. Its
[CPU audit](validation/extract_teacher_frozen32_audit.json) confirms 32 completed
updates, indices 0–31, and 8,192 transitions. Every actor and critic normalization
buffer is byte-identical to its initializer, with both counts fixed at 11,198;
107,909 actor and 107,265 critic network values changed. The optimizer retained
the fixed `1e-5` learning rate.

This run explicitly selected action standard deviation `0.01` after checkpoint
loading. The final effective values are approximately `0.0100094` for the first
translation component and `0.01` for the other five components. This changes
stochastic training exploration; deterministic evaluation uses the actor means.
The run metadata reports 217.56 seconds, versus 224.76 seconds for the outer
launcher. Embedded and sidecar training counters agree; only the final wall
time, calculated after checkpoint saving, appears solely in the sidecar.

Recorded-demonstration action MSE changed from 0.00003540 for BC to 0.00019250
for PPO; first-30-step MSE changed from 0.00005374 to 0.00087625. These CPU
comparisons confirm changed predictions, not improved or degraded physical
control. The selected extraction policy remains BC2000. The
[artifact manifest](validation/extract_teacher_frozen32_audit_artifacts.json)
binds exact weights, logs, metadata and the reproduced audit script.

A subsequent canonical extraction evaluation was externally stopped after
572.3 wall seconds (GNU timeout exit code 124). The last recorded progress was
step 528, one completed episode and zero successes, with 351.453 seconds in that
control step. The console does not report failure/timeout flags or a world ID.
There is no final evaluation JSON or NPZ trace, so this is **an incomplete
evaluation, not a completed 0/8 outcome**. The
[separate physical-run archive](validation/extract_teacher_frozen32_evaluation_incomplete.json)
preserves the raw observations and missing-artifact checks without modifying
the earlier CPU audit. Unchanged normalizers exclude running-statistic drift in
this checkpoint comparison; they do not identify the cause of a trajectory
change, numerical warning or slow physical step.
