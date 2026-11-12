# Optional feedback reference

`FeedbackReferenceController` is an experimental geometric controller. Its first
physical canonical-start check completed entry and exit in **8/8 independent
scenes**, each at step 229, with no task failures or timeouts. The run took 54.37 s;
the full configuration and terminal evidence are in
[`validation/feedback_exit_canonical.json`](validation/feedback_exit_canonical.json).
This establishes that one fixed-geometry reference rollout, not learned-policy
performance or recovery from perturbations. CPU tests separately establish its
observation and action contracts. Collection and evaluation do not select the
feedback variant automatically.

A subsequent physical collection executed independent Gaussian action noise
with standard deviation 0.02 in normalized servo units. It retained **31/32
successful entry/exit episodes** and 7,149 actual transitions across eight scenes
in 258.49 s. One episode failed at step 58 because needle/tissue coupling did not
converge within its existing 160-trial limit (force residual 0.00064 N); none timed
out. The solver tolerances were unchanged. The
[collection report](validation/feedback_exit_noise002_collection.json) preserves
all outcomes and source hashes. Clean feedback commands are imitation labels;
noisy executed commands determine the real trajectory, rewards and action history.
This collection still starts at the canonical pose and does not establish
recovery from arbitrary resets or learned-policy success.

```python
from isaaclab_suturebot.feedback_reference import (
    FeedbackReferenceController,
    FeedbackReferenceParameters,
)

controller = FeedbackReferenceController(geometry, config, stage="exit")
actions = controller(snapshots)  # float32 [number_of_scenes, 6], bounded to [-1, 1]
diagnostics = controller.decision(snapshots[0])
```

Only measured needle pose and commanded servo pose are read from snapshots.
Both appear in the privileged teacher's existing 43-dimensional observation.
The controller has no episode history and does not read elapsed physical time,
event state, velocity, or previous action. Fixed task geometry remains privileged
information; this controller is not a stereo policy.

Orientation supplies arc phase by projecting the transformed local radial axis
onto the planned circle. An angular interval shorter than one revolution permits
stateless unwrapping past pi during extraction. The nominal 3 mm/s speed and
0.5 s smooth ramp match the existing reference: the ramp parameter is recovered
from observed arc progress on each call. Canonical reset receives a small nonzero
first command. A held observation always produces the same command.

Translation and rotation errors relative to the circle attenuate advancement.
Large errors first command recovery to the measured phase's ideal circle pose.
Command-to-measured lag also attenuates advancement. A stalled needle keeps its
existing valid command rather than accumulating further phase indefinitely.
All outputs remain finite Cartesian servo increments; no physical pose is set.

Default provisional parameters are 0.1 mm maximum arc lookahead, position-error
attenuation from 25 to 100 micrometres, and orientation-error attenuation from
2.5 to 10 milliradians. The same thresholds gate servo lag. These thresholds need
physical validation: sustained tissue deflection could stop progression. Large
rotation errors, rotations beyond the planned range, contact recovery, force
limits, moving material targets and tissue damage are not solved by this local
controller. A radial axis perpendicular to the planned plane is rejected because
its projected phase is undefined. Task success still requires actual interaction
events under `TaskProgress`.

For context, the archived 32 successful clock-reference episodes have maximum
command-to-measured translation lag of 7.28 micrometres. This is useful for choosing
an initial gate range, but it does not validate feedback behavior off that path.

## Physical comparison after GPU allocation

Run this from the repository root only when the GPU is available. Both commands
use the same seed, reset offsets and ordinary success rules. The gate must prove
at least eight simultaneous scenes before either run starts. The guarded script
is a real file so Python's multiprocessing spawn can import its main module;
do not replace it with a Python stdin invocation.

```bash
scripts/with_mps.sh .venv/bin/python scripts/check_feedback_reference.py \
  --reference feedback --stage exit --num-envs 8 --seed 42 \
  --reset-position-noise 0.0003 --episode-seconds 16 \
  --gate outputs/scaling.json --output outputs/feedback_exit_check.json

scripts/with_mps.sh .venv/bin/python scripts/check_feedback_reference.py \
  --reference clock --stage exit --num-envs 8 --seed 42 \
  --reset-position-noise 0.0003 --episode-seconds 16 \
  --gate outputs/scaling.json --output outputs/clock_exit_check.json
```

Use `--stage extract` to compare tail clearance and `--reset-position-noise 0`
for canonical starts. The script reports exactly one episode per world and
captures terminal metrics immediately. Completed worlds receive zero subsequent
actions and are never reset. It prints a compact summary and writes the full
report, including accepted entry/exit errors, physical interaction events,
feedback decisions, configuration, source hashes and the validated scaling gate.
Source files and gate evidence must stay unchanged throughout the run. A completed
command means the report was written; inspect successes/failures/timeouts to
judge reachability. Even an eight-world pass is only preliminary physical
reference evidence, not learned-policy evaluation.

Before using feedback labels for behavior cloning, validate canonical resets,
perturbed resets and contact rollouts, then compare independent learned-policy
rollouts. Low offline imitation loss alone is insufficient; the earlier clock
reference initialization achieved low loss but zero successes in its eight-world
native evaluation.
