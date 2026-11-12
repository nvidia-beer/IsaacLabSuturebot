# What the validation establishes

The latest full project suite passed **630 tests and 224 subtests** in 25.97
seconds on 12 November 2026 at revision `928478e`, using
`SUTUREBOT_TEST_DEVICE=cuda:0 .venv/bin/python -m pytest -q`.
The [captured output](validation/project_validation_928478e.log) and
[exact command/runtime record](validation/project_validation_928478e.json)
identify this run, including the stereo renderer integration on CUDA. The earlier
[602-test run](validation/project_validation_1dd5dda.json) used the renderer's
CPU default; its scope remains recorded separately. All 35 warnings in the
latest run were PyTorch's dependency-level
`torch.jit.script` deprecation warning. The suite includes dataset lineage, replay preflight,
selected-checkpoint metadata, reset-variation configuration, extraction metrics,
output collision protection, optional physical recovery collection, retained
replay provenance summaries, accepted terminal snapshot reporting, teacher
optimizer-state reset, interrupted-evaluation prefix consistency and persistence
before cleanup, MPS signal/subprocess behavior, and CPU playback lifecycle
contracts. These tests
do not certify a visible desktop GUI; native viewport verification is separate.
These results describe the tested revision, not subsequent pending changes. The pinned
solver separately passed 612 tests with five existing expected failures. Ruff
lint and format checks passed for all 93 files under `src scripts tests`.
The preceding [formatting-only cleanup](validation/formatting_after_7086c22.json)
corrected six files with identical Python ASTs; its original diagnostics remain
archived. The earlier [615-test CUDA record](validation/project_validation_7086c22.json)
also remains available.
See [learning experiments](EXPERIMENTS.md) for actual teacher/student outcomes;
test counts alone are not evidence of task mastery.

A separate [fresh-clone setup smoke](validation/fresh_clone_setup_1dd5dda.json)
at `1dd5dda` initialized the exact local solver pin and installed the locked
Isaac Lab extra offline from the existing ARM64 cache. Both editable imports
resolved inside the new `/tmp` checkout; native task registration, bundled
recording loading and all five CLI help commands passed. The checkout stayed
clean and contained no copied weights or scaling gate. CUDA was hidden and no
simulation was constructed. The [console archive](validation/fresh_clone_setup_1dd5dda_console.txt)
records the initial sandbox cache-permission failure and successful authorized
offline retry. This verifies cached installation, not a cold-cache network
download, another operating system or GPU execution.

The [documentation and artifact audit](validation/documentation_audit_1dd5dda.json)
found no broken local links or section anchors and verified all selected model
hashes, required sidecars and evidence paths. Historical task-source hashes
resolve at their recorded Git revisions. One earlier synthetic BC-exit diagnostic
script was not preserved verbatim; its original hash remains explicitly marked
as historical in the [manifest](validation/feedback_exit_bc_weighted_artifacts.json).
The associated physical evaluation, model, trace and diagnostic-output hashes
still match. The original trace-analysis script was recovered and archived.

## Current physical and learned outcomes

- The required eight-scene gate passed before curriculum training. A later
  sixteen-scene free-space gate also passed. A fresh controlled contact
  comparison completed 340 frames in both configurations, measuring
  **55.92 environment steps/s with eight scenes and 39.95 with sixteen**.
  All scenes remained finite, entered and exited tissue, and reported no
  physical failure. Eight scenes remain the default; sixteen-scene contact
  reset timing is unmeasured. The historical interrupted reset trial remains
  explicitly incomplete. See [the comparison](validation/contact_8_vs_16_comparison.json).
- The PPO approach teacher completed 8/8 evaluations from independently perturbed
  free-air starts. The image-only two-frame stereo student also completed 8/8;
  blank and swapped image inputs each produced 0/8. These establish image and
  eye-order sensitivity for this scene, not general stereo depth estimation.
  A fresh [video evaluation](validation/approach_stereo_video.json) repeated 8/8
  approach successes in 13–22 control steps. The
  [saved learned-policy clip](media/approach_stereo_evaluation.mp4) contains 11
  sampled frames at 30 fps (0.367 seconds), followed by a two-second result slate.
  Its eight scene panes each contain left/right 192×144 views; completed panes
  hold their last sampled pre-action images.
- The feedback-initialized BC state teacher completed 8/8 canonical entry/exit
  episodes with zero PPO updates. The selected PPO teacher, initialized from
  that BC model with its observation normalization frozen, completed 8/8 in
  205 steps after 32 updates (8,192 transitions). Its entry and exit errors were
  about 46.5 and 24.3 micrometres, respectively. An earlier 26-update PPO
  checkpoint also completed 8/8, in 230–231 steps. These are state teachers,
  not camera-only exit policies; the identical canonical starts do not test
  generalization.
- The earlier image-only stereo entry/exit checkpoint `model_50.pt` completed
  [8/8 independent student-only evaluations](validation/exit_stereo_guided192_50.json)
  in 217 steps per scene. Entry errors were 0.150393–0.150469 mm and exit errors
  0.667904–0.671748 mm, within the declared 1 mm target tolerance. The
  [checkpoint and trace audit](validation/exit_stereo_guided192_50_audit.json)
  confirms 51 completed teacher-assisted training updates, but evaluation calls
  the student directly without teacher control. Every scene began at the same
  canonical pose. [Matched image ablations](validation/exit_stereo_guided192_50_ablations.json)
  produced 0/8 successes for blank images and 0/8 for swapped eyes. This supports
  image and eye-order sensitivity in this scene, not metric depth estimation or
  broader generalization. The later 192-update final checkpoint produced
  [0/8 successes](validation/exit_stereo_guided192_final.json); continued training
  did not preserve the earlier result.
- The **recommended stereo entry/exit policy** is
  `logs/exit_stereo_replay192_from50/model_interrupted.pt`. It completed 179 new
  updates (96 with teacher assistance and 83 without), initialized from the
  earlier student's 51 assisted entry/exit updates. Its exact interrupted
  checkpoint passed [8/8 deterministic evaluations](validation/exit_stereo_replay_interrupted_evaluation.json)
  in 198 steps, with entry errors 47.90–49.94 µm and exit errors 36.47–37.83 µm.
  The [trace and checkpoint audit](validation/exit_stereo_replay_interrupted_evaluation_audit.json)
  verifies its first episodes, model identity and image-only camera/history
  contract. A [fresh video evaluation](validation/exit_stereo_replay179_video.json)
  repeated 8/8. [Matched image interventions](validation/exit_stereo_replay179_ablations.json)
  produced eight timeouts without entry for blank images and eight task failures
  at steps 34–35 without entry for swapped eyes. These show image and eye-order
  sensitivity, not general metric-depth estimation. Its terminal engaged track
  remains about 5.515 mm: this is tip entry/exit, not full needle extraction.
  Already-successful initial weights, additional training and changed update
  organization prevent isolating replay's causal effect.
- [Translation-reset tests](RESET_VARIATION.md) gave the recommended student
  **8/8 at both 0.1 and 0.3 mm per-axis variation**, in 194–198 and 191–207 steps.
  The earlier student achieved 8/8 and 5/8 respectively, while the state teacher
  achieved 2/8 at 0.3 mm. The [comparison](validation/replay179_reset_comparison.json)
  verifies matched seed and reset configuration. A subsequent
  [0.3 mm numerical-trace evaluation](validation/exit_stereo_replay179_reset03_trace_audit.json)
  repeated 8/8 and directly recorded all eight initial needle/target poses and
  43D states as bit-identical to the earlier student/teacher trials. The original
  report-only runs and the 0.1 mm matching claim retain their source-derived
  qualification. Reset `x,y` are sampled from
  `[-a,a]` and `z` from `[0,a]`, defining a box rather than a norm ball. The same
  eight normalized seed-derived directions are reused at both amplitudes.
  These are limited same-geometry, same-camera reset tests.
- The geometric reference completed full-needle extraction in 8/8 scenes under
  the strict whole-shaft clearance check. This is physical reachability evidence,
  not learned extraction or thread pull-through.
- The canonical-start BC2000 **state policy** completed
  [8/8 learned full-needle extractions](validation/extract_bc_canonical2000_evaluation.json)
  at 696 steps (11.6 simulated seconds), after 2,000 behavior-cloning epochs and
  zero PPO updates. All scenes accepted entry at step 59 and target exit at step
  225. Errors were 42.17–42.32 µm and 28.32–28.82 µm respectively. The saved
  post-step clearance lower bounds were positive in every terminal transition:
  74.84–99.52 µm. The [independent audit](validation/extract_bc_canonical2000_audit.json)
  reproduces the recorded actions from the selected actor and audits 5,568
  physical transitions, with maximum off-arc needle error 62.6 µm and no
  backward arc increments above 10 nm. All eight initial poses were identical.
  This is privileged-state extraction, not stereo-only extraction or reset robustness.
  Exact terminal velocity and tissue snapshots were not saved: their task
  limits were enforced online, while the stored numeric clearance and a
  separate last-pre-action full-pad query provide distinct evidence. The
  earlier reset-perturbed-data BC2000 model remains a
  [failed 0/8 experiment](validation/extract_bc2000_canonical.json).

The [experiment reports](EXPERIMENTS.md) retain exact model identities, episode
outcomes, numerical traces and the interrupted PPO run's metadata. The baseline
contact evaluations use identical canonical starts; the separately labeled
translation probes vary the initial pose only. All use one configured pair,
and random seed changes alone do not test geometric robustness. A 298-second PPO collection
batch and the later worker failure also prevent a sustained training-throughput
claim. Their causes remain under investigation.

The [earlier model50 stereo trace analysis](validation/exit_stereo_guided192_50_trace_analysis.json)
contains 1,736 first-episode transitions with no backward arc increments. Its
maximum measured needle deviation from the planned reference arc was 1.105 mm
and 0.01407 radians; the commanded pose reached 1.123 mm and 0.01438 radians.
This path error is distinct from the accepted entry/exit event errors and is
substantially larger than the state teacher's. The final physical terminal
pose is absent from the pre-action trace. The
[artifact manifest](validation/exit_stereo_guided192_50_artifacts.json) binds
the exact weights, trace, evaluation, CPU analysis scripts, and plot.

For this periodic checkpoint, `infos` is null and its adjacent `run.json`
describes the entire completed 192-update run. That historical checkpoint's own
payload records iteration index 50 and **51 completed updates**: 13,056 training
transitions, all under teacher assistance. Update 50 collected with teacher
coefficient 0.71875; the saved coefficient 0.703125 applies to the next rollout.
Neither coefficient is used during student evaluation. The archive preserves
the original sidecar metadata and separately audits the selected payload,
avoiding a claim that `model_50.pt` had already completed 192 updates.
The [selected checkpoint manifest](validation/selected_checkpoints.json) lists
the chosen approach and exit policies, exact file hashes, known training counts,
and evidence paths; the failed final exit student is explicitly unselected.

The scaling prerequisite is a measured run of at least eight independently owned
MuJoCo needle/FEM tissue scenes. Commands are submitted to every worker before results
are collected. Overlapping worker time intervals demonstrate process concurrency;
they do not measure simultaneous GPU-kernel residency. Mesh resolution, material
parameters, convergence budgets and physical action limits remain part of the workload.

Generate current evidence before creating a training or inference environment:

```bash
python -m isaaclab_suturebot.scaling --num-envs 8 --device cuda:0 --output outputs/scaling.json
```

Schema 2 requires every declared check to be boolean `true`, positive finite volume
ratios for every world, nonzero workload counts and finite timing measurements. It
binds the run to solver Python contents, the phantom/needle USD dependency graph,
the phantom region numbering, Newton/Warp/MuJoCo/USD versions, Python, and the actual
processor identity (including CUDA GPU UUID and driver). A partially populated report,
an older schema, a changed physical configuration or stale code/assets does not pass.
The solver and runtime signatures must also remain unchanged during the benchmark.

The native Isaac Lab environment checks the same report before worker creation.
Target pair, tissue region, integration timestep, substeps, action scales, solver and
example arguments must match. Reset seed and free-air position perturbations may vary.
After an eight-world run, smaller inference runs are allowed; a larger world count
requires its own benchmark. Moving to another machine or changing the GPU/software
requires a fresh run. This is reproducible experiment evidence, not a signed security
attestation against a person deliberately fabricating JSON.

The default scaling motion stays above tissue. It verifies independent action response,
finite state, positive tetrahedral volumes, fixed boundaries, physical time progression
and selective resets. It does **not** establish successful puncture, target emergence,
needle extraction, articulated robot control, thread motion or learned-policy quality.

## Physical contact reference

A separate 340-frame reference-action run was inspected across eight scenes. It used
bounded Cartesian servo commands and the real MuJoCo/FEM interaction; it did not set
simulated poses to a scripted trajectory. All eight scenes remained finite and reported
no solver failure. First material entries occurred at about 1.0417 simulated seconds
with 0.052625–0.052656 mm target error; final target exits occurred at about 3.8042 seconds
with 0.034277–0.034291 mm error. Both are below the task's declared 1 mm tolerance.

Every scene recorded three entries and three exits. Intermediate events included the
wound gap and a reused opening, so requiring exactly one physical crossing would reject
this valid single-target-pair passage. Curriculum accounting uses the first intended
entry and a subsequent exit near the target, with goal errors captured at event time.
The default reference run ended with about 5.6672 mm of engaged needle/material track;
it therefore did **not** demonstrate the extraction stage. Measured throughput for
that contact run was approximately 21.06 environment steps per second.
An unrelated interactive example overlapped part of the initial measurement;
these timings are retained as preliminary evidence, not an uncontended speedup claim.

These numbers establish physical reachability in this illustrative model. They are
neither learned-policy success rates nor independently calibrated real-world accuracy.
The default synthetic pair also differs from the recorded dataset pair; see [DATA.md](DATA.md).

## Observation and task contracts

Unit tests construct the actual installed RSL-RL teacher MLP, critic and stereo CNN on
CPU through Isaac Lab's version-compatible configuration adapter. They check six action
outputs and the 43-dimensional teacher state. The default `--student-inputs stereo`
student selects only image history: previous left/right RGB, then current left/right
RGB, for 12 channels. It receives no commanded pose, action history, stage, or simulated
state. Deliberately poisoning every nonimage group with NaNs leaves its actions unchanged;
gradient checks establish that both eyes in both frames contribute to its output.
`--student-inputs stereo-command` adds the explicit 17-dimensional command proprioception
comparison. Both configurations complete actual CPU distillation rollouts and optimizer
updates. Image-only input disables the 1D normalizer because no 1D groups are selected.
Teacher checkpoint weights
load into the distillation teacher with identical outputs, and teacher action labels
are clipped to the same bounds as executed commands.
An additional [CPU isolation audit of the earlier model50 exit student](STUDENT_INPUT_ISOLATION.md)
loads its actual weights and confirms that nonimage inputs and other worlds'
images do not alter its output. This checks inference wiring; the physical image
ablations above supply separate behavioral evidence.

Task tests reject proximity-only insertion success, incorrect first entries, malformed
or nonfinite event evidence and failed solver states. They cover chronological event
consumption, moving material goals, duplicate reward prevention, selective reset,
intermediate wound crossings and extraction engagement. A failed trial stays failed
until reset. Passing these contracts supports running the workflow; train/evaluation
artifacts are still needed to establish learned behavior.

Extraction additionally requires a positive conservative clearance bound for the
entire finite-radius needle against the full deforming pad. The earlier
outside/zero-engagement criterion could finish too early. See the
[geometric proof and regression evidence](EXTRACTION_CLEARANCE.md).

The implemented stages are approach, insertion, target emergence and needle extraction.
Pickup, bimanual handoff, thread pull-through and knot tying remain outside this backend.

## Checkpoint identity and resumption

Training and evaluation check the declared stage, policy type, solver fingerprint,
physical configuration, asset hashes and dependency versions before loading a model.
A privileged teacher can initialize another curriculum stage. Distillation and
student evaluation require the original stage; student resumption also retains the
camera source and `--student-inputs` contract. The actual per-eye transforms, intrinsics,
distortion, resolution, history length, channel order and pixel preprocessing are checked
after renderer creation and before model loading. A state teacher can initialize either
student input variant with either camera source because the teacher does not consume images.
A different GPU requires its own
scaling evidence but does not by itself invalidate learned weights.

Final checkpoints embed run metadata. RSL-RL's periodic checkpoints use the adjacent
`run.json` when their `infos` field is empty. Keep that file beside periodic checkpoints.
Validation additionally exposes `validated_checkpoint_training`: the metadata
source, selected payload's iteration index, and its explicit guidance update
counter when present. The sidecar's run history remains unchanged. An iteration
label alone does not supply an exact completed PPO update count; unknown counts
remain null rather than being inferred as `iteration + 1`.
Resume into a new output directory: training rejects overwriting an existing
run or checkpoint directory so older task metadata remains intact.
Malformed metadata and model payloads inconsistent with their policy type are rejected.
An explicitly requested [student weight transfer](STUDENT_INITIALIZATION.md)
can initialize a new stage from a prior student's weights. It separately validates
the prior camera/input/physics contract, loads the new requested-stage teacher,
and retains a fresh student optimizer and iteration counter. This is distinct
from ordinary same-stage resumption and carries no prior success claim forward.
Older student input contracts are inferred only from their recorded runner observation
groups. Older single-frame camera metadata implies one frame and cannot silently load
into the two-frame default. Training metadata records the restored iteration index and
final iteration index; `iterations_completed_this_run` counts only the newly requested
iterations, not the prior checkpoint's history.
An interrupted run records completed logged updates separately and leaves the
exact completion count unknown if interruption occurred inside an update.
The CPU tests exercise the installed algorithm's actual PPO-to-teacher load and a
student/teacher/Adam-state save/load round trip. These checks establish compatibility;
they do not infer policy success from the presence of a checkpoint.

Evaluation JSON includes the validated checkpoint metadata, absolute checkpoint and
scaling-report paths, physical runtime identity, complete environment and runner
configurations, seed, episode outcomes and the actual rendered camera calibration.
State/reference controllers record a null camera and explicitly mark camera
observations disabled. Incomplete episodes remain null and count against the requested
episode denominator; they are never silently omitted from the reported success rate.
The optional [numerical trace](EVALUATION_TRACES.md) records pre-action snapshots
and executed actions with post-step task metrics. Its first-episode mask excludes
later automatic resets. Optional [student video](EVALUATION_VIDEO.md) records
the actual post-ablation newest left/right policy images, with completed panes
held and explicitly labeled as sampled pre-action views. Encoder cleanup and
atomic publication are tested, including a short real ffmpeg encode. These
recording contracts do not themselves establish policy success.

For a learned student, repeat evaluation with the same seed/checkpoint and
`--stereo-ablation blank` or `--stereo-ablation swap`. These diagnostics replace only
the policy's RGB history; a swap exchanges eyes independently in each frame and preserves
time order. Any configured command inputs and the simulated scene remain identical.
Each output records the ablation explicitly. Compare success and
trajectory errors with `--stereo-ablation none` before claiming image dependence.
The `stereo-command` comparison can exploit the fixed target pair and absolute commanded
pose. The image-only default removes that shortcut; nonzero CNN gradients alone still
do not establish learned stereo use. Two frames add motion information but do not expose
hidden contact history or material state directly.

## Learning pipeline smoke check

Eight native Isaac Lab scenes completed two PPO iterations with 16 rollout steps
per environment, saved `outputs/teacher_smoke/model_final.pt`, and then completed
two stereo-distillation iterations using that checkpoint. Both runs updated model
weights and saved their final checkpoint. These small runs validate runner,
observation, checkpoint and optimizer compatibility; they do not establish a
successful learned needle throw. This original smoke used the single-frame
`stereo-command` contract. Longer-run outcomes are recorded separately.
