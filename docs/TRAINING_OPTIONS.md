# Optional training settings

Teacher training accepts explicit learning-rate and PPO schedule overrides:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.train \
  --mode teacher --stage exit --num-envs 8 \
  --checkpoint logs/feedback_exit_bc_weighted/model_final.pt \
  --learning-rate 1e-5 --learning-rate-schedule fixed \
  --freeze-observation-normalization \
  --action-std 0.01 \
  --iterations 32 --output logs/exit_teacher_fixed
```

This is an optional conservative optimization setting, not a claim that the
resulting PPO policy succeeds. Physically evaluate the selected checkpoint
before using it as a distillation teacher.

`--learning-rate` must be positive and finite. An explicit value updates both
the PPO algorithm and every optimizer parameter group **after** checkpoint
loading, because loading Adam state otherwise restores the checkpoint's rate.
`--learning-rate-schedule` accepts `fixed` or `adaptive`; it changes the PPO
schedule without resetting optimizer moments, actor/critic parameters or
normalization. These options are teacher-only and are rejected in student mode.

Omitting either option preserves its existing behavior. With both omitted,
fresh PPO keeps its configured defaults and resumed PPO keeps the optimizer's
restored learning rate and existing configured schedule. No optimizer or model
state is modified by recording the effective settings.

Run metadata includes requested overrides and the effective learning rates for
all parameter groups, algorithm rate, schedule, and bounded Gaussian action
standard deviations immediately after loading and overrides. Adaptive scheduling
may change the rate during training, and PPO may learn its action standard
deviations; these metadata values describe initialization, not the final update.

## Keep fitted observation statistics fixed

`--freeze-observation-normalization` retains the loaded actor **and critic**
observation means, variances, standard deviations, and sample counts throughout
PPO training. Both neural networks and the action distribution still learn;
their training mode and gradients remain enabled. A loaded checkpoint with
positive fitted sample counts and finite statistics is required for both models.
The critic uses the same protection because changing its input transformation
would also change the pretrained value function independently of its optimizer.

This uses each RSL `EmpiricalNormalization` instance's existing `until` sample
limit, set to its loaded count. There is no global patch. In the pinned RSL 5.5.1,
PPO updates observation statistics **after** its gradient and KL checks. A small
learning rate therefore does not bound the resulting change in the policy's
input normalization. The [CPU counterfactual audit](NORMALIZATION_AUDIT.md)
shows this was a large source of output drift for the earlier exit teacher.
Freezing addresses that mechanism; it does not establish physical success.

By default, legacy checkpoints and new training retain ordinary running
normalization. A resumed checkpoint explicitly marked frozen inherits that
setting; `--no-freeze-observation-normalization` explicitly enables updates
again. Metadata records requested and effective settings plus actor/critic
counts and limits immediately after loading. RSL does not serialize `until`
in the model's `state_dict`, so resuming through this project's training command
restores it from the checkpoint metadata. An unrelated RSL runner loading only
model tensors would need to restore the setting separately. Student distillation
does not accept these flags: its privileged teacher already remains in evaluation
mode with fixed statistics.

CPU tests run real PPO rollout/return/gradient updates and verify that frozen
buffers stay bit-identical while actor and critic weights and optimizer state
change. They also cover metadata restoration after checkpoint load, explicit
unfreezing, ordinary running statistics, instance isolation, and rejection of
unfitted or invalid normalizers.

## Discard loaded optimizer moments explicitly

`--reset-optimizer` is an optional teacher-only initialization experiment and
requires `--checkpoint`. After loading, it clears the optimizer's per-parameter
state, including Adam moments and step counters, while retaining the optimizer
object and parameter groups. Actor/critic weights, observation normalization,
action distribution and loaded iteration counter are unchanged. Existing
learning-rate, schedule, normalization and exploration overrides still apply
afterward.

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.train \
  --mode teacher --stage extract --num-envs 8 \
  --checkpoint logs/extract_bc_canonical2000/model_final.pt \
  --reset-optimizer --freeze-observation-normalization \
  --learning-rate 1e-5 --learning-rate-schedule fixed --action-std 0.01 \
  --iterations 32 --output logs/new_extract_teacher_fresh_optimizer
```

Behavior-cloning checkpoints contain Adam history from a supervised objective.
Discarding it permits a separate comparison with fresh PPO optimizer state; it
is not an established cause of prior regression or a demonstrated improvement.
Physical evaluation remains necessary. Omitting the flag preserves loaded
optimizer state, including on later resumes: the reset is never inherited from
the source checkpoint's metadata.

`teacher_optimization` records `requested_reset_optimizer`,
`effective_optimizer_reset`, `cleared_optimizer_state_entries` and
`optimizer_state_entries_after_reset`. Counts refer to parameter-state entries,
not tensor elements. Resetting an already empty optimizer is explicitly recorded
as applied with zero entries cleared. These values describe initialization;
subsequent updates create new optimizer state. CPU tests load an actual PPO
checkpoint, verify preserved model tensors and parameter groups, and complete
a fresh PPO update with reset Adam counters. CLI and finalizer tests cover
early rejection, override ordering, completed and interrupted metadata.

## Set initial exploration independently of the policy mean

`--action-std 0.01` sets the Gaussian standard deviation after **all** checkpoint
loads. In teacher mode it changes only the actor's exploration; in student mode
it changes only the student's exploration. It leaves deterministic action means,
other model parameters, observation statistics, optimizer moments, and iteration
counters unchanged. A distillation teacher's weights and action distribution are
not modified by the student's option.

The valid range is `[1e-6, 0.3]`, matching RSL's numerical lower limit and this
task's explicit initial-exploration ceiling. The override lowers the model's
existing clamp minimum if necessary: for example, the teacher's usual `0.05`
minimum becomes `0.01`. Both RSL's scalar and cached logarithmic clamp limits
are updated. Existing bounds otherwise remain intact; the student originally
uses RSL's wider default limits. This is an initialization value, not a permanent
fixed variance: the training algorithm can subsequently update its learnable
standard-deviation parameter.

Omitting the flag preserves legacy behavior. New checkpoints record effective
standard deviations and clamp limits in top-level `exploration` metadata. On
resume those limits are restored, while the checkpoint's learned parameter value
is preserved. An explicit new value overrides it. A new student's limits come
from its own resumed or initial student checkpoint; they are never inherited
from the primary privileged teacher. Deterministic evaluation does not use this
exploration noise.

Smaller stochastic actions may reduce contact disturbances, but reduced solver
cost and physical learning performance require measurement. The CPU tests verify
actual sampled Gaussian variance after real PPO and distillation checkpoint
loads, as well as unchanged deterministic means and optimizer state; they make
no physical performance claim.

## Change the initial position distribution explicitly

Both training and evaluation accept `--reset-position-noise 0.0003` in meters.
Omitting it preserves the existing defaults: `0.0007` for approach and zero for
insert, exit, and extract. Explicit zero disables initialization perturbations.
Values must be finite and nonnegative; validation happens before physics starts.

This option changes only reset initialization: each world's existing independent
random generator samples X/Y offsets within the requested range and a nonnegative
Z offset. It does not teleport a running policy or change material/contact
parameters. Fresh and checkpoint-initialized runs may intentionally use a new
distribution. The current run's `environment_configuration.reset_position_noise_m`
records the actual value, while source-checkpoint metadata remains unchanged.
The option does not add state or command inputs to the default stereo student.
