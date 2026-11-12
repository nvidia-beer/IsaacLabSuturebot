# Local training and evaluation

Runs on 12 November 2026 used the GB10, eight physical scenes, the committed
solver submodule and a private CUDA MPS daemon. The eight-scene scaling gate
passed before any curriculum training. These are simulator experiments on one
fixed entry/exit pair, not real-robot results.

## State PPO approach teacher

`logs/approach_teacher/model_125.pt` is the selected checkpoint from a PPO run
with 32 transitions per environment per update. Its zero-based checkpoint index
corresponds to 126 updates and 32,256 collected transitions. The originally
requested 256-update run was stopped after this saved checkpoint to evaluate it.
The adjacent `run.json` remains marked incomplete for that original request.

Fresh-seed evaluation (`seed=123`, training seed 42) completed **8/8 approach
episodes**, in 11–21 control steps per scene. There were no task failures or
timeouts. Every scene started with an independent free-air translation
perturbation up to 0.7 mm per axis. Success requires recovering the canonical
pre-entry position within 0.2 mm and orientation within 0.15 rad, with linear
speed below 10 mm/s. This criterion does not require a settled dwell interval.
No tissue entry is required or claimed by this result.

The raw [evaluation report](validation/teacher_approach_125.json) includes each
episode, the seed, checkpoint identity and full runtime configuration. Reproduce:

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
  --controller teacher --stage approach \
  --checkpoint logs/approach_teacher/model_125.pt \
  --output outputs/teacher_approach_125.json
```

Checkpoints and TensorBoard events remain in the ignored local `logs/` tree.
Validation JSON and small preview images are tracked in Git; model weights are
not embedded in repository history.

## Temporal stereo integration

The current native eight-scene check passed with observation shape
`[8, 12, 144, 192]`: previous left/right RGB followed by current left/right RGB.
It exercised eight control steps and timeout resets through `DirectRLEnv` and
`NewtonSutureManager`. The [raw report](validation/native_stereo_192.json)
records the actual camera intrinsics, transforms, distance scale 0.65, and mean
left/right pixel difference of 12.16285 levels. The
[192×144 preview](media/stereo_eight_scenes_192.png) contains all eight pairs.
The earlier [96×72 report](validation/native_two_frame_stereo.json) is retained
as historical evidence. Unit tests separately verify that selected resets
cannot carry images from the prior episode into the new history. The training
and evaluation runs below exercise the RSL-RL integration.

## Geometric extraction reference

A fresh 840-step run completed physical needle extraction in **8/8 scenes** with
the strict full-shaft clearance criterion. All scenes first succeeded at step
700 (11.6667 seconds), with a conservative online clearance bound of 0.03211 mm.
The final state at 14 seconds had zero engaged track and a direct whole-capsule
clearance bound of at least 0.867072 mm against the full deformed pad. No scene
failed; fixed vertices were unchanged and the minimum tetrahedral volume ratio
was 0.999984974. The final-state archive hash and embedded metadata match the
recording report.

The [video](media/reference_extraction_certified.mp4),
[full physical trace](validation/reference_extraction_certified.json), and
[independent CPU certificate](validation/reference_extraction_certified_clearance.json)
are geometric-reference evidence, not learned extraction. The recording uses
finite six-dimensional servo actions; the physical solver determines the motion.
The earlier recording's step-672 status-only success is superseded by this new
criterion. [Artifact hashes](validation/extraction_certified_artifacts.json)
bind the saved video, reports, previews, final archive, and task implementation.

The optional **stateless feedback reference** subsequently completed a separate
clean extraction check: **8/8 first episodes at step 700 (11.6667 s)**, no failures
or timeouts, 113.20 s wall time. Each world started at the same canonical pose;
there was no reset or action noise. The actual terminal whole-needle clearance
lower bounds were +32.526–32.541 µm, with zero engagement, linear speed
0.123117 mm/s and angular speed 8.770–8.775 mrad/s. Accepted entry/goal-exit errors
were 52.635–52.674 µm and 34.297–34.311 µm. The strict clearance rule, not tip
status alone, produced completion. There is no angular-speed or dwell requirement.

The [feedback extraction report](validation/feedback_extract_canonical.json),
[terminal/source audit](validation/feedback_extract_canonical_analysis.json) and
[artifact manifest](validation/feedback_extract_canonical_artifacts.json) bind
source commit `973b5f0489ae9fbf7a8a0a8c9d37bf5817bddaf7` and the eight-scene gate.
The run accepted all 2,800 physical substeps per world without refinement. It
provides canonical geometric-controller evidence, not learned extraction,
randomized-start performance or stereo visibility evidence. It has no new video;
the preceding clock-reference clip is a separate recording. Detailed limits are
in [EXTRACTION_CLEARANCE.md](EXTRACTION_CLEARANCE.md#feedback-reference-extraction).

A following feedback extraction dataset retained **16/16 successful episodes**
from eight worlds × two episodes, **11,215 physical transitions**, and no failures
or timeouts. Each reset had independently sampled X/Y offsets within ±0.3 mm and
an upward Z offset within 0–0.3 mm; there were 16 distinct initial poses with
translation norms 0.175292–0.437278 mm. Each actual command added seeded Gaussian
noise with standard deviation 0.01 to the clean feedback label before clipping.
All episodes ended in 700–703 steps, with positive full-needle clearance bounds
of **1.642–95.924 µm**, zero engagement and accepted entry/exit errors of
34.691–56.341 µm / 3.880–36.771 µm. Collection took 212.57 s.

The [collection metadata](validation/feedback_extract_reset03_noise001_collection.json),
[dataset audit](validation/feedback_extract_reset03_noise001_analysis.json) and
[hash manifest](validation/feedback_extract_reset03_noise001_artifacts.json)
separate clean labels from noisy executed commands. All 67,290 executed action
components are reproduced bit-for-bit from the recorded seed and clipping rule;
23 components reach an action limit. Stored histories use those executed actions,
and returns agree with the episode rewards and boundaries. The NPZ contains no
camera images. These results establish successful reference demonstrations in
this small reset distribution. A behavior-cloned or PPO teacher still requires
its own independent physical extraction evaluation before any learned-extraction
claim.

### Extraction BC candidates and an incomplete evaluation

Two separate CPU fits used those same 11,215 physical transitions: 500 epochs
and 2,000 epochs. Both mask action history, weight the first 30 steps by ten,
use actor-only velocity dropout of 0.5, and initialize action standard deviation
to 0.05. **Both have zero PPO updates.** Their exact metadata and checkpoint hashes
are retained in the [fit/evaluation archive](validation/extract_bc_reset03_fit_evaluation_artifacts.json).

| CPU fitting metric | 500 epochs | 2,000 epochs |
| --- | ---: | ---: |
| Full-dataset action MSE | 0.000291222 | 0.000105747 |
| First 30 steps action MSE | 0.00361719 | 0.00104906 |
| Remaining steps action MSE | 0.000142506 | 0.0000635683 |
| Internal fitting wall time | 72.42 s | 299.85 s |

The 500-epoch candidate's eight-world physical evaluation used fresh seed 123,
0.3 mm reset bounds and a 16-second physical episode limit. It was externally
terminated at **600.0016 wall seconds, exit code 124**, before the evaluator wrote
a final report or trace. Its physical success, failure and episode-timeout counts
are **unknown**; this is not an observed 0/8 result. The
[incomplete-evaluation record](validation/extract_bc_reset03_evaluation_incomplete.json)
separates the coordinating execution-tool result from the
[saved console log](validation/extract_bc_reset03_evaluation_console.txt).

A [contemporaneous MuJoCo warning](validation/extract_bc_reset03_mujoco_warning.txt)
reports a nonfinite or excessively large acceleration at DOF 3 and simulation
time 7.9460. The warning does not identify a worker or establish whether it came
from an accepted step or a rejected solver trial. It does not establish the
cause of the external timeout or any final episode outcome.

The [CPU comparison](validation/extract_bc_reset03_500_2000_cpu_comparison.json)
finds a substantial error concentration in initial recovery: first-six-step MSE
falls from 0.0144140 to 0.004219 with longer fitting. When applying each predicted
action once to its recorded command pose without physics, backward nominal phase
increments below −1 µrad occur in 71/96 early rows for the 500-epoch candidate
and 17/96 for the 2,000-epoch candidate. Both reduce translation error at all 16
recorded starts in these instantaneous command probes. The diagnostic includes
explicitly synthetic pose probes; it is not a closed-loop rollout or evidence
that the longer fit completes extraction. Its
[source and artifact manifest](validation/extract_bc_initial_recovery_artifacts.json)
preserve these distinctions. Neither fitting loss nor the incomplete evaluation
establishes learned extraction.

The **2,000-epoch candidate subsequently completed a canonical evaluation with
0/8 extraction successes**. All eight worlds failed the task at steps 586–588;
none reached the 16-second episode timeout. This run used zero reset noise and
seed 123, so it is distinct from the incomplete 500-epoch evaluation with
0.3 mm reset bounds. All eight accepted the entry and goal-exit events before
failure, with errors 48.827–49.020 µm and 47.997–48.463 µm respectively. Those tip
events did not certify complete needle extraction.

The [completed report](validation/extract_bc2000_canonical.json),
[console log](validation/extract_bc2000_canonical_console.txt) and
[artifact manifest](validation/extract_bc2000_canonical_artifacts.json)
identify the exact zero-PPO checkpoint and 4,694 first-episode transitions.
The final JSON reports 236.58 wall seconds; the last in-loop progress line reports
234.22 seconds before final cleanup/trace writing, and the coordinating execution
wrapper reported 241.23 seconds. The numerical trace remains in local `outputs/`
with its SHA-256 archived. Task failures are recorded, but the report does not
retain per-world textual solver failure reasons; no specific physical root cause
is inferred from those flags. These candidates did not establish learned full
extraction despite lower offline fitting error. The selected validated
entry/exit policies are unchanged.

The [independent trace audit](validation/extract_bc2000_canonical_trace_analysis.json)
locates accepted entry at step 56 and goal exit at step 224 in all eight worlds.
Mean measured displacement from the planned arc grows from 0.125 mm at pre-action
step 500 to 3.00 mm at 550 and 8.96 mm at 585. In contrast, action MSE on the
recorded demonstrations stays around 0.000053–0.000064 over steps 500–699; there
is no corresponding late spike in offline fitting error. The learned rollout's
historical force feature reaches 0.370 N and current deformation reaches 6.69 mm,
versus 0.00345 N and 0.184 mm in the demonstrations. All four saved observation
normalizer buffers exactly match a fresh update on the fitting dataset, so this
audit finds no normalization-statistics drift.

CPU counterfactual replacements of the force/deformation inputs have negligible
effect through step 500 and partially reduce command error later. They do not
establish what first caused the path departure. Actual trace poses are world
coordinates; demonstration world positions reconstructed with the rest entry
point are only approximate because material entry points move. The
[analysis provenance](validation/extract_bc2000_trace_analysis_artifacts.json)
preserves those limits and the exact scripts.

![Actual BC2000 extraction path departure and diagnostic state ranges](media/extract_bc2000_canonical_diagnostics.png)

### Canonical extraction dataset and learned BC extraction

A narrower collection used zero reset noise, retaining **16/16 successful
feedback-reference episodes**, 11,198 transitions and 1,403 vector steps. All
episodes share **one unique full initial state**; independent 0.01-standard-deviation
action noise supplies physical trajectory variation. Completion took 698–702
steps, with positive whole-needle clearance bounds of 10.516–106.803 µm, zero
engagement, entry errors of 34.860–56.342 µm and goal-exit errors of
1.723–40.183 µm. Collection took 213.25 s. The
[raw metadata](validation/feedback_extract_canonical_noise001_collection.json),
[audit](validation/feedback_extract_canonical_noise001_analysis.json) and
[manifest](validation/feedback_extract_canonical_noise001_artifacts.json)
record source commit `4deae34` and the exact dataset hash.

The [comparison with perturbed starts](validation/feedback_extract_dataset_comparison.json)
confirms matching physics/controller/task implementation hashes, exact seeded
executed-action reconstruction and valid episode histories in both collections.
The canonical dataset removes initial-pose diversity; it does not establish
randomized-start recovery. Both long extraction datasets give about 31% of total
transition weight to the first 30 steps under the existing ×10 actor weighting.

`logs/extract_bc_canonical500/model_final.pt` is a **new, physically untested
500-epoch BC initializer**, not a selected validated policy. It has zero PPO
updates and uses the same action-history mask, ×10 initial weighting, velocity
dropout 0.5 and initial action standard deviation 0.05. Full-dataset action MSE
is 0.0000506838, first-30-step MSE 0.0000620726 and remaining-step MSE 0.0000501738.
The [fit metadata](validation/extract_bc_canonical500_fit.json) and
[checkpoint/log hashes](validation/extract_bc_canonical500_fit_artifacts.json)
identify SHA-256 `72615328694245144d8de62eb404c4eb6ab395bc9933d67639661922c72734d2`.
The fit took 125.85 s internally while a separate GPU training job was active;
this timing is not a clean cross-run throughput comparison. Physical evaluation
is required before attributing extraction success to the checkpoint.

A separate 2,000-epoch fit of that same canonical dataset has zero PPO updates.
Its overall action MSE is 0.0000353981,
first-30-step MSE 0.0000537394 and remaining-step MSE 0.0000345767. The
[raw fit metadata](validation/extract_bc_canonical2000_fit.json) and
[compact checkpoint audit](validation/extract_bc_canonical2000_fit_artifacts.json)
identify `logs/extract_bc_canonical2000/model_final.pt`, SHA-256
`96a7d7def0685a6cc3b8583a845ae858fc281d086f66d68b53059e6394eacfbc`.
The checkpoint contains finite actor/critic weights and metadata matching the
saved fit. The original fit archive marks the then-untested checkpoint; the
subsequent physical result follows below. Internal fit time
was 512.02 s, with a 514.11 s coordinator-reported wrapper time, again overlapping
GPU replay training. Lower offline loss does not establish physical completion.

The subsequent learned-teacher evaluation completed **8/8 full extractions at
696 control steps (11.6 simulated seconds)**, with no failures or timeouts.
The actual post-action whole-needle clearance lower bound was positive in every
world: **+74.835 to +99.521 µm**. Accepted entry errors were 42.170–42.316 µm and
goal-exit errors 28.317–28.818 µm. The
[raw evaluation](validation/extract_bc_canonical2000_evaluation.json),
[console log](validation/extract_bc_canonical2000_evaluation_console.txt) and
[checkpoint/trace manifest](validation/extract_bc_canonical2000_evaluation_artifacts.json)
bind source `51f8959` and the same BC checkpoint SHA above. The evaluation took
117.094 s and retained 5,568 first-episode transitions.

This is learned control from the privileged 43-feature teacher observation,
with previous actions masked, **not camera-only extraction or PPO training**.
All eight workers shared one full initial state, with zero reset noise; seed
123 does not make those canonical starts distinct. The task's positive clearance
certificate covers the complete finite-radius needle. Success also enforces
the existing linear-speed and engagement limits, but the saved velocity/state
arrays are pre-action, so this report does not invent an exact post-terminal
velocity, angular-speed limit or settled dwell. Articulated grasp, thread and
knot handling remain outside the backend.

The [independent CPU audit](validation/extract_bc_canonical2000_audit.json)
reproduces actor outputs within 6.56e-7 and reports maximum measured path
deviation of 62.56 µm and orientation error of 2.120 mrad. Its
[trajectory plot](media/extract_bc_canonical2000_trace.png) and
[audit provenance](validation/extract_bc_canonical2000_audit_artifacts.json)
retain the exact computation. Reconstructing each nonterminal post-step
clearance from the following pre-action pose matches the recorded bound within
9e-12 m. A separate last-pre-action geometric check is explicitly distinct from
an unavailable terminal deformed-mesh query.

Re-evaluate this exact BC checkpoint with a fresh output path:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller teacher --stage extract --num-envs 8 --seed 123 \
  --checkpoint logs/extract_bc_canonical2000/model_final.pt \
  --reset-position-noise 0 --episode-seconds 16 \
  --output outputs/new_extract_bc_canonical2000_evaluation.json \
  --trace-output outputs/new_extract_bc_canonical2000_evaluation.npz
```

### Extraction PPO refinement: incomplete physical evaluation

A separate 32-update PPO refinement started from the passing canonical
extraction BC2000 checkpoint, using a fixed learning rate of `1e-5`, frozen
observation normalization and initial stochastic action standard deviation 0.01.
The [checkpoint audit](validation/extract_teacher_frozen32_audit.json) verifies
8,192 training transitions and byte-identical actor/critic normalization buffers.
The new checkpoint is `logs/extract_teacher_frozen32/model_final.pt`, SHA-256
`0bd796be7dd61cf9bc34b44ff1e39551335c75d34a7ab52cf7628560602b3f29`.

Its canonical deterministic extraction evaluation under source `ae6e4bf` was
externally stopped after **572.3 wall seconds**, with GNU timeout exit code 124.
The last progress line records step 528, **one completed episode and zero
successes**, with **351.453 seconds spent in that one control step**. It does not
print a world ID or failure/timeout flags. Seven worlds remained incomplete at
that record. No final evaluation JSON or NPZ trace was written; **this is not a
completed 0/8 result**, and final episode accounting is unknown.

The [incomplete-evaluation archive](validation/extract_teacher_frozen32_evaluation_incomplete.json)
and [raw console](validation/extract_teacher_frozen32_evaluation_console.txt)
preserve the observed progress, timeout provenance and missing-artifact checks.
The accumulated MuJoCo log contains contemporaneous acceleration-instability
warnings, but identifies neither the worker nor whether the warning arose in
an accepted state or rejected trial. It does not establish the cause of the
slow step or external timeout. Fixed normalizer buffers also do not establish
that other trained weight changes preserved physical behavior. The selected
extraction teacher remains the independently validated **BC2000** checkpoint.

### Full-extraction stereo training: interrupted after 127 updates

`logs/extract_stereo_replay192` starts a separate camera-only extraction student
from the previously evaluated replay179 exit student. Its primary teacher is
the validated **BC2000 extraction model with zero PPO updates**, not the
incompletely evaluated extraction PPO candidate. The initial student does have
earlier exit-PPO ancestry; these two branches are preserved separately in the
run metadata.

The [first saved payload audit](validation/extract_stereo_replay_model0_cpu_audit.json)
binds source `1dd5dda` and confirms one completed update, 256 physical captures,
unchanged primary-teacher tensors, and changed student CNN/MLP weights. Both
replay rings retain episode-zero steps 0–31 in all eight worlds, with no terminal
records. The new saved coverage fields describe retained episode-step intervals,
not geometric phase or successful extraction. The
[manifest and reusable audit source](validation/extract_stereo_replay_model0_artifacts.json)
preserve checkpoint identities and verify coverage bookkeeping.

This run requested 192 updates, 64 warmup/64 decay guidance, 8,192 expert and 2,048
recent records, and student action standard deviation 1e-6. It uses eight worlds,
canonical resets, 16-second episodes and only two temporal stereo RGB pairs.
The planned GNU timeout is 1,770 seconds with an outer tool cap of 1,800 seconds.
Those are run settings, not completion evidence. **No learned stereo extraction
result is established by this initial training audit.**

The later [model50 payload audit](validation/extract_stereo_replay_model50_cpu_audit.json)
confirms 51 completed updates, 13,056 captures and teacher coefficient one.
BC2000 teacher tensors remain unchanged. Its
[retained-coverage and action-scale audit](validation/extract_stereo_replay_model50_coverage.json)
finds, in every world's expert ring, episode-zero steps 608–695, a complete
terminated episode-one at steps 0–695, and episode-two steps 0–239. Thus the
expert ring contains both the full temporal union and an individual complete
episode. The recent ring contains only episode-one steps 680–695 and episode-two
steps 0–239; it has neither complete coverage nor an individual complete episode.
Done flags do not distinguish success, failure or timeout. Saved log-standard-
deviation parameters are unchanged from model0, corresponding to approximately
1e-6 on all six axes. The [model50 manifest](validation/extract_stereo_replay_model50_artifacts.json)
binds these checks to the exact checkpoint; none is a student-only extraction
evaluation.

The preserved [model100 candidate audit](validation/extract_stereo_replay_model100_artifacts.json)
confirms **101 completed updates**, 25,856 physical captures and 3,232 actual
optimizer minibatch steps. Its last training rollout used teacher coefficient
0.4375; all BC2000 teacher tensors remain unchanged. The frozen expert buffer
contains the temporal union 0–695 without a complete individual episode, and
the recent ring contains episode-four steps 192–447 in every world. The final
run sidecar describes the later 127-update interruption, not this periodic
candidate's training count. This CPU audit does not establish physical
extraction success; a fresh evaluation is separate.

The [model125 audit](validation/extract_stereo_replay_model125_cpu_audit.json)
contains **126 completed updates and 32,256 captures**. Its last optimized rollout
used teacher coefficient 0.046875; the saved coefficient for the next rollout is
0.03125. All teacher tensors remain identical to BC2000, including the four
normalization buffers and count 11,198. The image-only student has observation
normalization disabled and no saved running-normalizer buffers.

Its frozen expert buffer retains episode-one steps 360–695 and episode-two
steps 0–687 in every world. The union still covers 0–695, but **no individual
complete episode remains**. The recent buffer contains only episode-five steps
293–548, without a terminal record. The
[coverage/scale audit](validation/extract_stereo_replay_model125_coverage.json)
preserves these distinctions; action-scale parameters remain approximately 1e-6.

The [scalar snapshot](media/extract_stereo_replay_progress127.json) includes one
later completed update: **127 logged updates**, indices 0–126. It has no recorded
metrics for the subsequent collection at update 127. All recorded rollouts still
used positive teacher assistance. Observed behavior loss was 0.00001475 at update
50, 0.00002206 at update 100, 0.00504692 at update 125 and 0.00243949 at update 126.
These losses use changing sampled replay records and do not establish policy
success or failure. The [normalizer/scalar snapshot](validation/extract_stereo_replay_model125_training_snapshot.json)
and [inspected plot](media/extract_stereo_replay_progress127.png) distinguish the
saved 126-update checkpoint from the 127-update log; neither certifies a completed
192-update run or unassisted extraction.

The trainer was subsequently stopped with **SIGINT after 127 completed updates**
when collection stopped producing new updates. It saved
`logs/extract_stereo_replay192/model_interrupted.pt`, SHA-256
`dc2e40eeec082918d4350a78976b47f1a1100f31a5ce316b96a0442c78a0e903`.
The [final interruption record](validation/extract_stereo_replay127_interruption.json)
distinguishes this deliberate stop (exit 130, 986.55 seconds wrapper time) from
the configured 1,770-second timeout, which was **not reached**. Final run metadata
reports 969.22 seconds internally and `training_completed: false`.

The [saved-payload audit](validation/extract_stereo_replay127_interrupted_cpu_audit.json)
confirms **32,512 transitions in completed optimized rollouts plus 184 captures
from 23 vector steps of the unfinished next rollout**, totaling 32,696. Each
optimizer state records 4,064 minibatch steps, matching 127 × 32. The last
completed rollout used teacher coefficient 0.03125; the partial next rollout
used 0.015625. **No unassisted update or unassisted captured transition occurred.**
BC2000 teacher tensors, including normalization, remain unchanged. The
[coverage audit](validation/extract_stereo_replay127_interrupted_coverage.json)
retains the frozen expert union described above, without a complete individual
episode; its recent ring contains episode-five steps 348–603 in every world.
The [final inspected plot](media/extract_stereo_replay127_interrupted_training.png)
and [snapshot](media/extract_stereo_replay127_interrupted_training.json) cover
exactly the 127 logged updates. Earlier candidate checkpoints are preserved;
these training artifacts do not establish a camera-only extraction result.

The archived console contains 382 Warp illegal-memory-access messages during
shutdown. The first follows the checkpoint-saved JSON in captured output; the
traceback ends in `KeyboardInterrupt` while waiting for a solver-worker reply.
Warning lines have **no timestamps**, so their underlying fault time and cause
are not established. They do not by themselves explain the preceding stall or
identify a failed physical episode. The
[artifact manifest](validation/extract_stereo_replay127_interrupted_artifacts.json)
binds the full console, run metadata, CPU checks and plotting sources.

### Extraction student model50 evaluation: incomplete wall timeout

A fresh deterministic evaluation of the earlier **51-update `model_50.pt`**
used eight canonical worlds, a 16-second episode cap and source `1dd5dda`.
The external 420-second cap ended it with exit 124 after 422.31 seconds of
wrapper time. The [last recorded progress](validation/extract_stereo_replay50_evaluation_incomplete.json)
was step 681, one completed episode and zero successes; the console does not
identify that episode's world or failure/timeout classification. No final JSON,
trace NPZ or published video exists. **This is an incomplete evaluation, not a
final 0/8 result.** Complete camera-only extraction remains unverified.

The [raw-evidence manifest](validation/extract_stereo_replay50_evaluation_incomplete_artifacts.json)
binds the exact model50 checkpoint, console and accumulated MuJoCo warning log.
The evaluation console itself has no warnings. The shared warning file includes
an acceleration-instability message at wall timestamp 06:39:38, simulation time
11.7125, but lacks a worker/run identifier or accepted/rejected-trial context.
It does not establish the cause of the wall timeout or a physical outcome.

### Extraction student model100 evaluation: incomplete, no partial artifacts

The separate 101-update `model_100.pt` candidate was evaluated under source
`7086c22`, using eight canonical worlds and a 16-second episode horizon. An
external 360-second limit ended execution with exit 124 after 362.248 seconds
of wrapper time. The [last recorded progress](validation/extract_stereo_replay100_evaluation_incomplete.json)
was step **559**, with **one completed episode and zero successes**. No world ID
or failure/timeout flag was printed, so that episode is classified only as
completed without success; the remaining seven outcomes are unavailable.
This is **not a final 0/8 result**.

Although that source included interruption-aware reporting, no JSON report,
trace NPZ or published video was written in this execution. The archive
explicitly records their absence. The console contains no warnings; a separate
accumulated MuJoCo log contains later acceleration warnings without run/worker
or accepted-trial context. Neither the cause of collection stalling nor the
reason partial artifacts were not published is established. The
[artifact manifest](validation/extract_stereo_replay100_evaluation_incomplete_artifacts.json)
binds the exact checkpoint, raw logs, source hashes and earlier CPU count audit.
Complete stereo extraction remains unverified; the validated entry/exit policy
and BC2000 state-policy extraction are separate results.

A subsequent **real interruption probe**, source `928478e`, successfully
preserved [partial JSON](validation/extract_stereo_replay100_interrupt_probe.json),
[NPZ](validation/extract_stereo_replay100_interrupt_probe.npz) and
[video](media/extract_stereo_replay100_interrupt_probe.mp4) before cleanup.
It used the same model100 candidate with `INT` at 180 seconds and a 30-second
kill grace. The wrapper returned 124 after 190.543 seconds; the final report
snapshot took 177.200 seconds before subsequent cleanup. The
[audit](validation/extract_stereo_replay100_interrupt_probe_audit.json) verifies
559 completed control steps, one known task failure in world 4, zero observed
successes, and **seven unknown outcomes with overall success rate `null`**.
The pending vector step was discarded, preserving matching report/trace counts.

World 4's accepted terminal state reports `Regional FEM inverted an element:
minimum J=-0.0076564`. This identifies the reported failure, not its initiating
cause or the outcomes of earlier artifact-free runs. It had accepted entry/exit
but still retained 5.881 mm engaged track and no extraction-clearance bound.
The [inspected video slate](media/extract_stereo_replay100_interrupt_probe_slate.png)
shows one failure and seven incomplete worlds. This is successful evidence
preservation, **not successful extraction or a final 0/8 evaluation**; see
[terminal reporting details](TERMINAL_EVIDENCE.md#observed-native-interruption-probe).

## Stereo approach student

`logs/approach_stereo_192/model_final.pt` completed 128 distillation updates
(32,768 transitions) using the PPO approach teacher above. It receives only
two consecutive left/right RGB pairs at 192×144 per eye. It has no commanded
pose, joint state, tissue state or privileged needle pose input. The synthetic
camera distance scale is 0.65; the checkpoint records the numerical camera
calibration and channel ordering.

All three evaluations use the same checkpoint, seed 123, eight independent
0.7 mm free-air reset perturbations and ordinary approach criteria:

| Camera input | Successful first episodes | Outcome |
| --- | ---: | --- |
| [Normal stereo](validation/approach_stereo_192_none.json) | **8/8** | 13–22 control steps; no failures or timeouts |
| [Both images blank](validation/approach_stereo_192_blank.json) | **0/8** | Eight failures, all with an accepted tissue entry |
| [Left/right swapped](validation/approach_stereo_192_swap.json) | **0/8** | Eight failures; no successful approaches |

These results demonstrate sensitivity to the images and eye ordering in this
fixed synthetic scene. They do not by themselves prove metric stereo depth
estimation, generalization to new geometry or cameras, or real-world transfer.
Approach success is not insertion/exit success. The full reports retain exact
checkpoint SHA-256, calibration, physical runtime, seed and per-world outcomes.

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
  --controller student --stage approach \
  --checkpoint logs/approach_stereo_192/model_final.pt \
  --output outputs/approach_stereo_192_none.json
# Repeat with --stereo-ablation blank or --stereo-ablation swap and new outputs.
```

A fresh [recorded evaluation](validation/approach_stereo_video.json) of the same
student again completed 8/8 approaches in 13–22 steps, with no failures or timeouts.
It took 34.21 seconds including launch, video encoding and cleanup. The
[learned-policy video](media/approach_stereo_evaluation.mp4) displays the actual
current left/right policy inputs for all eight worlds: 11 sampled frames at
30 fps, or 0.367 seconds of playback, followed by a two-second outcome slate.
It is deliberately short because approach completes in at most 22 control steps.
Completed panes retain their last sampled pre-action view, not a terminal render.
This clip demonstrates learned approach only; it does not depict learned
insertion, exit or extraction.

## Learned entry/exit teacher initialized from feedback

`logs/feedback_exit_bc_weighted/model_final.pt` completed **8/8 physical exit
episodes** using its deterministic learned actor. Every world accepted the first
entry at control step 60 and the target exit at step 227 (3.7833 simulated seconds).
There were no failures or timeouts. Entry errors ranged from 49.415–49.492 µm and
exit errors from 26.472–26.624 µm, measured against the configured simulator pair.
These are simulator event-position errors, not real-world accuracy measurements.

This checkpoint has **zero PPO updates**. Its 500-epoch CPU behavior-cloning fit
used 7,149 actual physical transitions from 32 feedback-reference episodes, with
canonical resets and normalized Gaussian action noise of standard deviation 0.02.
The collection completed 31 episodes successfully and retained one failed episode.
Fitting masks previous actions, weights the first 30 steps by 10, and applies
actor-only velocity dropout with probability 0.5. The critic uses the original
recorded observations and returns. Final ordinary action MSE was 0.00013652;
the first-30-step MSE was 0.00014524. The physical evaluation, rather than these
training losses, establishes this checkpoint's canonical control result.

The eight evaluation worlds all started at the **same canonical pose**. Seed 123
does not introduce contact-stage pose variation when reset noise is zero. This
is repeated execution across eight physical workers, not eight independent
geometries or evidence of randomized-start generalization. No camera input,
reference controller or reference commands are supplied to the learned teacher
during evaluation. It receives the privileged 43-value state.

The [evaluation](validation/feedback_exit_bc_weighted.json),
[fit metadata](validation/feedback_exit_bc_weighted_fit.json), and
[artifact hashes](validation/feedback_exit_bc_weighted_artifacts.json) identify
the exact checkpoint and data. A [CPU trace audit](validation/feedback_exit_bc_weighted_trace_analysis.json)
checks all 1,816 first-episode transitions. Measured arc progress never moved
backwards; median advance was 49.65 µm per control step. Maximum off-arc position
and orientation errors were 12.66 µm and 0.686 mrad. The largest servo position
lag was 7.54 µm. Offline feedback recovery gates remained fully open throughout,
so this run did not exercise large-error recovery. The
[synthetic CPU probes](validation/feedback_exit_bc_weighted_cpu_diagnosis.json)
still show weak responses to isolated command-orientation perturbations; those
probes are diagnostic counterfactuals, not physical rollouts.

![Actual learned rollout and physical reference demonstrations](media/feedback_exit_bc_weighted_trace.png)

The plot averages eight learned worlds and the available demonstration episodes
at each control step. Recorded poses are from immediately before each action;
event metrics are from after the step. The terminal physical pose is therefore
not part of the saved pre-action trace. See [reference initialization](REFERENCE_INITIALIZATION.md)
for collection, fit and evaluation commands. Subsequent PPO evaluation is reported
below. A stereo exit student requires its own physical evaluation.

## Selected PPO entry/exit teacher with frozen normalization

`logs/exit_teacher_frozen32/model_final.pt` is the selected state entry/exit
teacher. It completed **32 PPO updates and 8,192 PPO transitions** from the
feedback BC initializer above, using a fixed learning rate of `1e-5` and frozen
loaded actor/critic observation normalization. This was a new run from BC, not
a continuation of the older 26-update PPO checkpoint below. All 32 requested
updates completed; the final zero-based runner index is 31. The
[CPU normalization audit](NORMALIZATION_AUDIT.md) verifies both models' four
normalization buffers remain byte-identical to BC at count 7,149 while their
weights change. Exploration standard deviation remained 0.05 in this run.

Its deterministic physical evaluation completed **8/8 exits**, all at control
step **205 (3.4167 simulated seconds)**. First entry occurred at step 51 in every
world. Entry errors were **46.464–46.532 µm** and target-exit errors
**24.215–24.294 µm**, with no failures or timeouts. Evaluation wall time was
55.80 seconds including launch and cleanup. These are simulator event-position
errors for the configured pair, not real-world accuracy measurements.

| Deterministic teacher | First-entry error | Target-exit error | Exit control step |
| --- | ---: | ---: | ---: |
| BC, zero PPO updates | 0.049415–0.049492 mm | 0.026472–0.026624 mm | 227 |
| Earlier PPO, 26 updates | 0.705803–0.705944 mm | 0.525497–0.535468 mm | 230–231 |
| Selected PPO, 32 updates, frozen normalization | 0.046464–0.046532 mm | 0.024215–0.024294 mm | 205 |

All three evaluations used eight copies of the same noiseless canonical start,
with privileged state and no camera or reference-controller input. The new
checkpoint completed sooner and with smaller event errors in these evaluations.
The PPO configurations changed learning rate/schedule as well as normalization,
so this is not a controlled attribution of improvement to normalization alone.
Repeated workers do not establish robustness to different starts, geometry,
camera placement, or physical materials.

The [CPU trace analysis](validation/exit_teacher_frozen32_trace_analysis.json)
covers all **1,640 first-episode transitions**, with one unique initial position
and no later auto-reset transitions. Measured arc progress never moved backwards;
median advance was 53.70 µm per control step. The maximum measured/commanded
off-arc position error was 44.75 µm, orientation error 5.381 mrad, and servo
position lag 7.45 µm. The off-arc errors exceed the BC trace's 12.66 µm and
0.686 mrad despite the smaller target-event errors. These are different metrics;
task completion does not require exactly reproducing the reference arc.

![Selected frozen-normalization PPO teacher and physical feedback demonstrations](media/exit_teacher_frozen32_trace.png)

The plot averages the eight learned worlds and available demonstration episodes
at each control step. Poses are pre-action; event metrics are post-step, so the
terminal physical pose is not included in the trace. Feedback commands in this
analysis are computed offline for comparison and never drive the evaluated
learned policy. The [raw evaluation](validation/exit_teacher_frozen32.json),
[completed training metadata](validation/exit_teacher_frozen32_run.json), and
[artifact manifest](validation/exit_teacher_frozen32_artifacts.json) bind the
checkpoint, original trace, BC dataset lineage, analysis code, plot, and audit.
The generic analyzer now resolves nested checkpoint ancestry and rejects
conflicting dataset identities.

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller teacher --stage exit \
  --checkpoint logs/exit_teacher_frozen32/model_final.pt \
  --output outputs/exit_teacher_frozen32.json \
  --trace-output outputs/exit_teacher_frozen32_trace.npz
```

This teacher was selected for the guided stereo-student experiment below.
Assisted training does not establish student success.

<a id="selected-image-only-stereo-entryexit-checkpoint"></a>

## Earlier validated image-only stereo entry/exit checkpoint

This model50 is preserved as historical evidence. The subsequently validated
[replay179 checkpoint](#deterministic-evaluation-of-the-interrupted-checkpoint)
is now recommended after its canonical, ablation and reset tests.

`logs/exit_stereo_guided192/model_50.pt` completed **8/8 entry/exit episodes**
in a separate deterministic, teacher-free evaluation. All scenes reached the
target exit at control step **217**, with entry errors of **0.150393–0.150469 mm**
and exit errors of **0.667904–0.671748 mm**. There were no task failures,
timeouts or solver failures. Both event errors satisfy the unchanged 1 mm
criterion. Evaluation wall time was 68.61 seconds including launch and cleanup.

This checkpoint was saved after **51 distillation updates**, or
13,056 new physical transitions, in the guided training run described below.
Its earlier approach initialization is separate. Teacher assistance was used
during training; the evaluated policy receives only the two-frame stereo image
history and executes its own actions, with no privileged teacher or reference
controller. Its exact SHA-256 is
`5e18bdcee1cd6e03adfabfe326fc8c190079cbd3ac295915b5298978f9a7208f`.

All eight scenes start at the same canonical pose with the same fixed pair,
geometry and cameras. This proves canonical entry/exit for this saved student;
it does not establish randomized-start or real-world generalization, full
needle extraction, articulated control or thread handling. Its
[raw evaluation](validation/exit_stereo_guided192_50.json),
[trace analysis](validation/exit_stereo_guided192_50_trace_analysis.json),
[checkpoint audit](validation/exit_stereo_guided192_50_audit.json), and
[artifact manifest](validation/exit_stereo_guided192_50_artifacts.json) must be
distinguished from the failed final model below. The periodic payload's saved
iteration 50 establishes 51 completed updates; its adjacent `run.json` describes
the subsequently completed 192-update run. The audit preserves that distinction.
Measured arc progress does not move backwards, but maximum actual position
deviation from the reference arc is 1.105 mm and orientation deviation is
14.07 mrad. Task completion does not imply exact teacher-trajectory reproduction.
More training did not preserve the selected checkpoint's result.

Separate camera ablations used this same deterministic checkpoint, seed 123,
eight canonical starts, numerical camera calibration and physical runtime:

| Policy image input | Successful exits | First-episode outcome |
| --- | ---: | --- |
| [Normal stereo](validation/exit_stereo_guided192_50.json) | **8/8** | Success at step 217 |
| [Both images blank](validation/exit_stereo_guided192_50_blank.json) | **0/8** | Task failures at step 458; valid initial entries, no target exit |
| [Left/right swapped](validation/exit_stereo_guided192_50_swap.json) | **0/8** | Task failures at steps 331–360; valid initial entries, no target exit |

Blank-input first-entry errors were 0.333471–0.335690 mm; swapped-input errors
were 0.525193–0.525865 mm. Neither ablation accepted a goal exit, and neither
ended through timeout. The [comparison manifest](validation/exit_stereo_guided192_50_ablations.json)
hashes each raw report and verifies matching checkpoint, camera, runtime,
episode limit and reset configuration. These results demonstrate image and
eye-order sensitivity for this canonical scene. They do not prove metric stereo
depth estimation, robustness to camera/geometry changes, or real-world transfer.

A fresh [video evaluation](validation/exit_stereo_guided192_50_video.json)
repeated **8/8** exits, all at step 217, with entry errors 0.150298–0.150548 mm
and exit errors 0.667232–0.670070 mm. There were no failures or timeouts.
The [learned entry/exit clip](media/exit_stereo_guided192_50.mp4) shows actual
policy inputs from all eight worlds. Its 109 sampled frames at 30 fps provide
3.633 seconds of playback, followed by a two-second outcome slate. Each physical
episode lasts 3.617 seconds. The
[contact sheet](media/exit_stereo_guided192_50_contact_sheet.png) contains enlarged
world 0 left/right crops from five moments and the actual all-world result slate;
it adds no renders. [Video provenance](validation/exit_stereo_guided192_50_video_artifacts.json)
binds the exact checkpoint, raw report, MP4 and crop indices. This is learned
entry/exit, distinct from the geometric-reference full-extraction video.

## Guided stereo exit: later training collapse

`logs/exit_stereo_guided192/model_final.pt` completed all **192 distillation
updates**, collecting **49,152 physical transitions** in eight scenes. It
initialized only its student weights from the successful stereo approach model;
the fixed label/assistance teacher was the frozen-normalization PPO exit model
above. Student input remained two consecutive left/right RGB pairs, with no
privileged state or commanded pose. Training used a 32-update teacher warmup,
64-update assistance decay, and student action noise standard deviation 0.01.
All 192 updates completed in 854.84 seconds. This elapsed time is not an
uncontended scaling benchmark.

The final deterministic, **teacher-free** evaluation completed **0/8 exits**.
Every world reached the 720-step, 12-second timeout without an entry, task
failure or solver failure. Evaluation wall time was 59.52 seconds including
startup, video encoding and cleanup. All worlds used the same canonical start.
The [raw evaluation](validation/exit_stereo_guided192_final.json),
[completed training metadata](validation/exit_stereo_guided192_run.json), and
[artifact identities](validation/exit_stereo_guided192_artifacts.json) retain
the exact failed checkpoint, teacher, initializer, trace and local failure video.
This failed final checkpoint does not invalidate the separately evaluated
51-update exit student above or the successful approach model. It demonstrates
that choosing the final file solely because more updates completed would select
a worse controller in this run.

![Completed guided stereo training; final unassisted evaluation failed](media/exit_stereo_guided192_training.png)

The [training-curve snapshot](media/exit_stereo_guided192_training.json) contains
all update indices 0–191: 96 with recorded positive teacher assistance and 96
with zero assistance. Eleven episode-success-rate records equal 1, all at or
before update 70; all 16 later records equal 0. The other 165 updates have no
episode-success record and remain gaps. Behavior loss was 0.000109 at update 31,
0.21827 at update 96, and 0.18551 at update 191. Success during assistance was
not evidence of independent student control. Episodes can also cross assistance
phases; no missing observation is inferred from the schedule.

The [CPU motion audit](validation/exit_stereo_guided192_final_trace_analysis.json)
shows persistent wrong motion, rather than an immobile needle. All **5,760**
first-episode actions are the same clipped vector:
`[-0.492455, -0.998157, 0.991317, 1.0, 0.750144, -0.089657]`.
The saved command translation reconstructs from those actions to numerical
precision, and maximum measured position lag behind the command is 0.57 µm.

| Pre-action quantity, world 0 | Initial sample | Last sample, 11.9833 s |
| --- | ---: | ---: |
| Needle body position, mm | (29.482, -38.584, 15.616) | (-5.925, -110.351, 86.892) |
| Needle-tip height, mm | 2.223 | 99.021 |
| Tip distance to configured entry, mm | 2.314 | 122.911 |
| Unwrapped orientation projection relative to initial pose, rad | 0 | -8.593 |

The needle body moves 107.165 mm from its initial position. This large off-path
motion makes its orientation projection unsuitable as a distance travelled
along the intended insertion arc; it rotates backwards relative to the planned
direction instead. The last recorded pose precedes the terminal action, so it
is not the exact timeout state. All eight recorded worlds show the same motion.

An independent [CPU network probe](validation/exit_stereo_guided192_cnn_diagnosis.json)
helps explain the constant actions. All checkpoint parameters are finite, but
seven nonblack synthetic image patterns drive all 128 final hidden ELU outputs
to exactly -1 in float32. Their preactivations range from -1257 to -17.425; the
resulting clipped actions match the physical trace within 2.39e-7. A black image
still produces a different output. This establishes severe saturation for the
tested inputs, not universal input-independence or a complete audit of actual
frame delivery. The [exact probe source](validation/exit_stereo_guided192_cnn_probe.py.txt)
is archived unchanged. The next student experiment needs training stability and
physical evaluation, rather than treating completed updates or early assisted
success as task mastery.

Reproduce the saved-trace audit without launching physics:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python scripts/analyze_student_trace.py \
  --trace outputs/exit_stereo_guided192_final_trace.npz \
  --evaluation outputs/exit_stereo_guided192_final.json \
  --geometry-report outputs/feedback_exit_canonical.json \
  --output outputs/exit_stereo_guided192_final_trace_analysis.json
```

## Replay continuation: interrupted after 179 updates

The replay run requested 192 updates but reached its **1,470-second external
wall-time cap after 179 completed updates** (indices 0–178). It saved
`logs/exit_stereo_replay192_from50/model_interrupted.pt`, SHA-256
`723e99d0fc177bf637dc0af2494663be56d65b835e62fe2b313c0b60cd7b5224`.
The coordinator's tool result reported exit code 124 and 1,472.307 s wrapper
time; the run sidecar records 1,466.594 s internally and
`training_completed: false`. These are execution-limit observations, not
physical task outcomes. The interruption archive predates physical evaluation;
the subsequent deterministic result below passed without changing the incomplete
training status. At this interruption audit the earlier student retained broader
evaluation evidence; replay179's subsequent tests and recommendation appear below.

There are 45,824 transitions in completed optimized rollouts and another 120
captured transitions from 15 vector steps in the unfinished next rollout:
45,944 captures in total. The saved 5,728 sampled optimizer minibatches equal
179 × 32; the partial rollout did not receive an additional update. The
[interrupted payload audit](validation/exit_stereo_replay179_interrupted_cpu_audit.json)
confirms all teacher tensors remain bit-identical to frozen32 and 12 student
CNN/MLP tensors changed. Its `infos` matches the final sidecar except for
`wall_seconds`, added after saving. The
[raw run metadata](validation/exit_stereo_replay179_interrupted_run.json),
[console log](validation/exit_stereo_replay179_interrupted_console.txt) and
[artifact manifest](validation/exit_stereo_replay179_interrupted_artifacts.json)
bind this interrupted checkpoint, source `4deae34`, and the time-cap evidence.

![Replay training stopped after 179 logged updates](media/exit_stereo_replay179_training.png)

The [recorded curve snapshot](media/exit_stereo_replay179_training.json)
contains 96 assisted and 83 student-only updates, with final recorded behavior
loss 0.00206354. Episode outcomes and loss in that training plot do not establish
an independent unassisted evaluation result. The archived audit is for the
interrupted payload, not the earlier periodic `model_175.pt`.

### Deterministic evaluation of the interrupted checkpoint

The exact interrupted checkpoint subsequently completed **8/8 canonical entry/exit
episodes**, all at step **198** (3.3 simulated seconds), without teacher guidance,
failures or timeouts. Accepted entry errors were **47.901–49.940 µm** and goal-exit
errors **36.474–37.832 µm**. The report records 56.322 s internally; the coordinating
wrapper took 61.189 s. The [raw report](validation/exit_stereo_replay_interrupted_evaluation.json),
[complete numeric trace](validation/exit_stereo_replay_interrupted_evaluation_trace.npz),
[CPU audit](validation/exit_stereo_replay_interrupted_evaluation_audit.json) and
[artifact manifest](validation/exit_stereo_replay_interrupted_evaluation_artifacts.json)
bind the checkpoint SHA above and evaluation source `51f8959`.

All 1,584 transitions belong to the first episode in their respective worlds;
all worlds first entered at step 49 and exited at step 198. They share one full
initial state. The measured needle's maximum off-arc position/orientation errors
were 51.085 µm and 5.521 mrad, with no backward arc increments exceeding 10 nm.
The saved model has only the 12-channel temporal stereo input, and its numerical
camera/history contract matches the evaluation. No RGB frames were retained in
this trace, so it cannot independently reproduce actions from the images.

Stochastic training included unsuccessful episodes; the separate deterministic
evaluation succeeded. RSL's training path samples the student action distribution
(recorded initial standard deviation 0.01) before guidance blending, whereas
evaluation uses the student model's deterministic output without guidance. These
are different execution conditions, not contradictory outcomes. This check does
not establish robust stochastic execution or complete extraction.

Reset-variation tests had not yet completed for this
checkpoint at the canonical-video audit; both subsequently passed as documented
below, promoting replay179 to the recommended stereo exit policy. It remains a possible extraction
student initializer, not a demonstrated extraction student. It started from
already-passing exit weights and changed update organization as well as replay,
so the lower event errors do not isolate a causal replay effect.

A fresh [video evaluation](validation/exit_stereo_replay179_video.json), source
`1dd5dda`, again passed **8/8 at step 198**. Entry errors were 46.947–48.202 µm,
exit errors 36.773–37.547 µm; internal wall time was 57.775 seconds and the wrapper
took 62.672 seconds. The [168,791-byte clip](media/exit_stereo_replay179_video.mp4)
contains 99 sampled policy-input frames at 30 fps followed by 60 outcome-slate
frames. Its [inspected contact sheet](media/exit_stereo_replay179_video_contact_sheet.png)
shows world 0 before control steps 0, 48, 98, 148 and 196 plus the real slate.
The held last image is not a terminal-state render. Accepted post-action terminal
snapshots were separately captured before auto-reset: engaged track length
remained **5.514–5.518 mm**, and no extraction-clearance certificate was requested
for this exit stage. This visually recorded success remains a single entry/exit
primitive. The [terminal/video audit](validation/exit_stereo_replay179_video_audit.json)
and [artifact manifest](validation/exit_stereo_replay179_video_artifacts.json)
preserve exact checkpoint, camera, video and report identities.

The subsequent [matched camera ablations](validation/exit_stereo_replay179_ablations.json)
used the same checkpoint, seed 123, canonical reset configuration, numerical
camera/history contract, solver identity and 12-second episode limit. The full
environment and runner configurations match exactly across all three reports.

| Input | Completed exit episodes | Observed outcome |
| --- | ---: | --- |
| Normal stereo, recorded above | **8/8** | Success at step 198 |
| [Both eyes blank](validation/exit_stereo_replay179_blank.json) | **0/8** | Eight episode timeouts at step 720; no accepted entry or exit |
| [Left/right swapped](validation/exit_stereo_replay179_swap.json) | **0/8** | Eight task failures at steps 34–35; no accepted entry or exit |

Every first episode completed, so these are final observed outcomes. They show
dependence on the images and eye ordering in this fixed scene, without proving
metric depth estimation or generalization. Only the normal run encoded video;
the wall times are not a performance comparison. The
[raw-report and source manifest](validation/exit_stereo_replay179_ablations_artifacts.json)
preserves the complete reports, logs and CPU matching checks.

The subsequent [0.1 mm reset-box test](validation/exit_stereo_replay179_reset01.json)
passed **8/8 at steps 194–198**, with entry errors 37.434–102.005 µm and exit errors
30.488–93.591 µm. Seed, full environment configuration, physics and camera match
the earlier model50 test. This report has no initial-pose trace; the
[draw audit](validation/exit_stereo_replay179_reset01_audit.json) reconstructs
the expected same seed-123 offsets and agrees with the earlier measured offsets
within float rounding, without claiming new direct pose measurements. See
[reset semantics and limits](RESET_VARIATION.md#replay179-continuation-at-both-amplitudes).
The [0.3 mm test](validation/exit_stereo_replay179_reset03.json) also passed
**8/8 at steps 191–207**, with entry errors 19.444–334.570 µm and exit errors
55.774–222.469 µm. The earlier model50 and its frozen teacher completed 5/8 and
2/8 at that larger setting. Source-derived draws match the earlier measured
offsets within 2.89 nm, but new initial poses were not recorded. The
[combined reset audit](validation/replay179_reset_comparison.json) preserves that
limit and the reused eight seed-derived directions. With canonical, video,
blank/swap and both reset tests complete, **replay179 is now the recommended
stereo entry/exit checkpoint**; model50 remains a historical validated result.
This does not isolate a causal replay improvement or establish broad
generalization. No full stereo extraction is established.

A distinct [fresh 0.3 mm trace-backed evaluation](validation/exit_stereo_replay179_reset03_trace.json)
again passed **8/8**, at steps `[207, 192, 199, 200, 195, 200, 191, 195]`.
Its [direct comparison audit](validation/exit_stereo_replay179_reset03_trace_audit.json)
finds every initial needle pose, command pose and 43-value state vector
bit-identical to the earlier model50 and state-teacher 0.3 mm traces. This
provides measured matching-start evidence for the fresh run, while the original
report-only runs remain correctly labeled above. The 1,579 first-episode
transitions exclude 77 later samples, all with zero executed actions. Entry
errors were 19.443–319.584 µm and exit errors 55.948–221.765 µm; terminal engaged
track remained 5.182–5.530 mm. The [full trace and manifest](validation/exit_stereo_replay179_reset03_trace_artifacts.json)
are archived. No claim of complete stereo extraction follows from this result.

### Earlier periodic checkpoint audit

`logs/exit_stereo_replay192_from50/model_50.pt` contains **51 new distillation
updates and 13,056 captured physical transitions**. The
[CPU payload audit](validation/exit_stereo_replay192_model50_cpu_audit.json)
checks all 13 teacher state tensors and buffers against the primary frozen32
teacher: they are bit-identical. Twelve student CNN/MLP tensors changed from
the selected initial exit student. The last executed rollout used teacher
coefficient 0.71875; the saved coefficient for the next rollout is 0.703125.
These checks establish checkpoint identity and training bookkeeping, not
unassisted physical success.

The saved payload reports 2,048 expert and 2,048 recent records, 1,632 sampled
minibatches, and an expert ring frozen after assistance first fell below one.
The exact schedule captured 33 teacher-only rollouts because update 32 still
used coefficient one. Each ring retains 256 vector steps across eight worlds.
The checkpoint omits replay buffers and per-episode provenance, so actual
phase coverage cannot be certified from it and full training resume is not
supported. The [initial model audit](validation/exit_stereo_replay192_model0_cpu_audit.json)
and [audit manifest](validation/exit_stereo_replay192_cpu_audit_artifacts.json)
preserve the earlier snapshot and reproduction source.

This continuation starts from the **already-passing exit student**, whereas
the earlier guided192 run started from the approach student. Replay also
changes minibatch and optimizer-update organization. Any later difference in
outcome cannot isolate a causal effect of replay, and low training loss alone
does not establish task completion.

## Earlier PPO configuration and slow rollout

The earlier `logs/exit_teacher_feedback/model_25.pt` completed **8/8 canonical
exit episodes** after **26 PPO updates and 6,656 PPO transitions** from the BC
initialization above. The checkpoint's saved iteration index is zero-based 25.
Every world accepted its first entry at step 37; seven reached the target exit
at step 230 and one at step 231. There were no failures or timeouts.

That result preserved task completion but did **not** demonstrate an improvement
over BC. Its errors remain below the configured 1 mm event-position tolerance, while
being larger than the BC errors. The
[actual trace comparison](validation/exit_teacher_25_trace_analysis.json) also
shows a broader trajectory: maximum measured/commanded position error relative
to the original reference arc was 2.070 mm, compared with 0.01266 mm for BC.
Maximum off-arc orientation error was 38.0 mrad versus 0.686 mrad. The recorded
peak deformation diagnostic was 0.481 mm versus 0.177 mm, and the interface-force
diagnostic reached 0.0326 N versus 0.00336 N. These are simulator diagnostics;
they do not establish real-tissue safety or a calibrated damage measure. The
success criterion checks the target events and does not require reproducing the
reference arc or minimizing those diagnostics.

![BC and earlier 26-update PPO teacher physical traces](media/exit_teacher_25_comparison.png)

The original run requested 128 updates and was interrupted after 29 logged
updates (indices 0–28). Its preserved
[training metadata](validation/exit_teacher_feedback_interrupted_run.json) is
correctly marked incomplete. `model_interrupted.pt` was saved for recovery;
`model_25.pt` is the distinct checkpoint evaluated for this earlier run. The
[raw evaluation](validation/exit_teacher_25.json) and
[artifact manifest](validation/exit_teacher_25_artifacts.json) record the exact
evaluated SHA-256 and both saved model identities. Neither replaces the selected
completed frozen-normalization checkpoint above.

At training iteration 24, collecting 32 steps per world took 298.093 seconds;
the corresponding optimizer update took 0.056 seconds. The archived performance
events establish a collection slowdown but not its cause. The evaluation trace
contains 1,841 first-episode control transitions and seven later frozen-action
worker transitions while the final world finished. It does not contain adaptive
solver-step counts or solver timing counters, so those cannot be reconstructed
from the saved poses. This run is not evidence of sustained training throughput.

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller teacher --stage exit \
  --checkpoint logs/exit_teacher_feedback/model_25.pt \
  --output outputs/exit_teacher_25.json \
  --trace-output outputs/exit_teacher_25_trace.npz
```

## Interpretation limits

An optional geometric-reference behavior-cloning initializer collected 32/32
successful physical entry/exit demonstrations across eight scenes. Its first
100-epoch fit reduced action training MSE from 0.0715 to 0.000438, but a separate
closed-loop evaluation completed **0/8 exit episodes**: six never entered tissue
and two entered without reaching the exit before the 12-second time limit.
The [failed evaluation](validation/reference_initialized_teacher_100.json) is
retained. These weights have zero PPO updates and are not a trained PPO teacher.
Low imitation loss alone did not establish usable control.

Masking the previous-action features and fitting for 300 epochs reduced training
MSE to 0.000173 but also completed **0/8** exit episodes. All eight timed out
without entering tissue. The [masked initializer evaluation](validation/reference_exit_bc_masked.json)
is retained; removing that shortcut alone did not solve closed-loop control.

Later stages currently start at the same canonical pre-entry pose. Different
random seeds alone do not establish geometric robustness for those stages.
Task completion establishes a valid first entry followed by the target exit;
intermediate wound-gap crossings are permitted. It does not certify minimum
tissue damage or prohibit every possible extra off-path puncture.

The physical training scene has a held curved needle and deformable tissue.
The prepared scene loaded by `fem_dvrk` replays measured rigid-body poses; that
replay's imported 14 bodies and zero joints describe the recording scene, not
every bundled asset. The separate original `suturebot_rig.usda` imports 18 bodies
and 18 joints, including two driven PSM chains. The [CPU actuation diagnostic](ARTICULATION.md)
verifies finite joint motion and RCM constraints in that original rig. It does
not attach its free needle or combine the arm with puncture physics. Pickup,
bimanual handoff, articulated arm control, trailing thread and knot tying are
outside the implemented training backend.
