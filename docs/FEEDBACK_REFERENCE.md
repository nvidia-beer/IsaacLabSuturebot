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

A subsequent **clean full-extraction check also passed 8/8**, at step 700
(11.6667 simulated seconds), with zero reset noise, no action exploration and no
failures/timeouts. The live complete-needle clearance bound was positive in every
world: **32.526–32.541 micrometres**. All had zero engaged track, terminal linear
speed 0.123117 mm/s and angular speed 8.770–8.775 mrad/s. Accepted entry errors were
52.635–52.674 micrometres and goal-exit errors 34.297–34.311 micrometres. The
[physical report](validation/feedback_extract_canonical.json) and
[terminal/source audit](validation/feedback_extract_canonical_analysis.json)
bind the exact controller, task, gate and source commit. See
[the extraction evidence](EXTRACTION_CLEARANCE.md#feedback-reference-extraction).
This validates the canonical geometric controller in eight separate physical
workers; it does not establish perturbed-start recovery, learned extraction,
settled dwell or stereo observability. No video was recorded for this run.

An extraction collection then exercised **16 distinct perturbed starts across
eight worlds, two episodes each**, plus Gaussian action noise of standard
deviation 0.01 in normalized servo units. All **16/16 episodes succeeded** in
700–703 control steps, retaining 11,215 actual transitions over 1,405 vector
steps. The reset bound was 0.3 mm per coordinate: X/Y were drawn uniformly from
±0.3 mm, while Z used the absolute draw to remain above the tissue. Actual initial
translation norms ranged from 0.175292 to 0.437278 mm; orientation was unchanged.

Every recorded terminal clearance bound was positive, from **+1.642 to
+95.924 µm**, and engagement was zero. Accepted first-entry errors ranged from
34.691–56.341 µm and goal-exit errors from 3.880–36.771 µm. There were no failures
or timeouts; collection took 212.57 s. The [raw metadata](validation/feedback_extract_reset03_noise001_collection.json),
[CPU dataset audit](validation/feedback_extract_reset03_noise001_analysis.json)
and [hash manifest](validation/feedback_extract_reset03_noise001_artifacts.json)
preserve all outcomes and identify the local NPZ dataset. The audit reconstructs
every executed action exactly from the clean labels, seeded Gaussian draws and
clipping, and checks that subsequent action-history features contain the actual
executed commands. It also reproduces the 16 seeded reset offsets within
2.457 nm of float32 feature reconstruction. These are recorded physical recovery
transitions, not synthetic state augmentation. Demonstration success does not
establish learned extraction, stereo control or generalization beyond this small
fixed-scene reset distribution.

The resulting 500- and 2,000-epoch BC fits have zero PPO updates. The first
candidate's physical evaluation was externally stopped at 600 wall seconds
without a final report or trace, so its episode outcomes remain unknown.
[The fitting and incomplete-evaluation evidence](EXPERIMENTS.md#extraction-bc-candidates-and-an-incomplete-evaluation)
does not establish learned extraction.
The 2,000-epoch candidate later completed a canonical test with **0/8 extraction
successes**: all worlds failed at steps 586–588 after accepted entry and goal-exit
events, without episode timeouts. Its [completed report](validation/extract_bc2000_canonical.json)
is separate from the successful geometric-reference demonstrations.

A narrower canonical-reset collection then retained another **16/16 successful
reference episodes**, with 11,198 transitions and one unique initial state.
Normalized action noise remained 0.01; all whole-needle clearance bounds were
positive, 10.516–106.803 µm. The
[dataset comparison](validation/feedback_extract_dataset_comparison.json)
distinguishes this repeated-start coverage from the earlier 16 perturbed starts.
Its 500-epoch BC fit remains physically untested. The separate 2,000-epoch fit
subsequently achieved **8/8 learned full extractions at step 696**, with zero PPO
updates. Actual terminal whole-needle clearance bounds were +74.835–99.521 µm;
accepted entry/goal-exit errors were 42.170–42.316/28.317–28.818 µm. This is a
privileged-state teacher at one repeated canonical start, not stereo extraction
or perturbed-start robustness. See [the independent physical evaluation and fit provenance](EXPERIMENTS.md#canonical-extraction-dataset-and-learned-bc-extraction).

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
validation beyond the documented fixed-scene runs: sustained tissue deflection
could stop progression. Large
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
New reports also retain post-action `terminal_evidence`: complete-needle clearance
bound, separate linear/angular speeds, engaged length and status. Their
`extraction_success_requirements` exposes the existing strict linear-speed limit
of 10 mm/s and engaged-length limit of 10 micrometres. There is no angular-speed
limit or dwell requirement, so an extraction pass is not a settling guarantee.
See [the certificate and nominal camera screen](EXTRACTION_CLEARANCE.md).
Source files and gate evidence must stay unchanged throughout the run. A completed
command means the report was written; inspect successes/failures/timeouts to
judge reachability. Even an eight-world pass is only preliminary physical
reference evidence, not learned-policy evaluation.

Before using feedback labels for behavior cloning, validate canonical resets,
perturbed resets and contact rollouts, then compare independent learned-policy
rollouts. Low offline imitation loss alone is insufficient; the earlier clock
reference initialization achieved low loss but zero successes in its eight-world
native evaluation.
