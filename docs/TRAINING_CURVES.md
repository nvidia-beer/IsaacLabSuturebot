# Recorded training curves

Generate a PNG and compact JSON snapshot of an actual RSL TensorBoard run:

```bash
.venv/bin/python scripts/plot_training.py \
  --log-dir logs/exit_stereo_guided192 \
  --output outputs/exit_stereo_guided192_training
```

The command reads logs on the CPU and can be rerun while training appends new
events. It plots `Loss/behavior`, `Episode/success_rate`,
`Perf/collection_time`, and `Loss/teacher_fraction`. The last metric is a
guidance coefficient, despite the logger's `Loss` namespace. Background colors
identify recorded teacher-assisted rollout updates (`β > 0`), recorded
student-only updates (`β = 0`), or unknown guidance. Planned future schedule
values are not plotted as observations.

Episode success appears only where TensorBoard recorded it. Missing and
nonfinite values remain gaps; success is never carried forward or replaced by
zero. These are training outcomes, not held-out policy evaluation. An episode
reported during a student-only update may have begun during earlier teacher
assistance, so its success alone does not establish an unassisted rollout.

The JSON includes the last recorded zero-based update index, observed update
count, count of updates with both finite behavior and collection metrics, exact
aligned metric values, missing/nonfinite steps, and guidance-phase counts.
Duplicate tag/step records use the latest wall-clock timestamp, with later
records resolving exact timestamp ties. It also hashes the PNG, plotting script,
run metadata, and exact event-file prefixes used for the snapshot. Each prefix
hash remains verifiable against the first `prefix_bytes` of the original event
file after further events are appended. A partial trailing TensorBoard record
is left to its reader's normal incomplete-record handling and contributes no
invented scalar values.

The [saved preview](media/exit_stereo_guided192_training.png) and
[snapshot summary](media/exit_stereo_guided192_training.json) now cover the
completed 192-update run, indices 0–191. They show 96 assisted and 96
student-only updates. A separately evaluated checkpoint saved after 51 updates
completed 8/8 canonical exits without teacher assistance. The final checkpoint
timed out in all eight worlds with no entry; see
[the earlier validated student](EXPERIMENTS.md#selected-image-only-stereo-entryexit-checkpoint)
and [the later collapse](EXPERIMENTS.md#guided-stereo-exit-later-training-collapse).
The JSON retains the snapshot timestamp and exact event prefixes. Regenerate
the figure when inspecting a different or subsequently extended run.

The [replay continuation preview](media/exit_stereo_replay179_training.png) and
[exact snapshot](media/exit_stereo_replay179_training.json) stop at index 178:
**179 completed updates**, with 96 assisted and 83 student-only updates. That
run hit a 1,470-second external cap before its requested 192 updates and saved
`model_interrupted.pt`. Another 120 captured transitions belonged to the
unfinished next rollout; they do not constitute an extra plotted update.
Final recorded behavior loss is 0.00206354. See the
[interruption and checkpoint audit](EXPERIMENTS.md#replay-continuation-interrupted-after-179-updates).
The training snapshot preceded physical evaluation. A subsequent independent
deterministic evaluation of that exact interrupted checkpoint passed **8/8
canonical exits at step 198**; see [the report and trace audit](EXPERIMENTS.md#deterministic-evaluation-of-the-interrupted-checkpoint).
Unsuccessful stochastic training episodes remain in the plot. Training samples
the action distribution before any guidance blend; evaluation uses deterministic
student output. That distinction does not establish robust stochastic execution.

The replay continuation starts from the already-passing exit student, whereas
the earlier guided192 run started from the approach student. Its minibatch and
optimizer organization also differ. Comparing these plots does not isolate the
causal effect of replay, and training success is not a replacement for a fresh
physical rollout.

The separate extraction-student [progress plot](media/extract_stereo_replay_progress127.png)
and [snapshot](media/extract_stereo_replay_progress127.json) include 127 recorded
updates, indices 0–126, all with positive teacher assistance. The stable
`model_125.pt` contains only 126 completed updates; update 126 is a later log
record. No metric is invented for the unfinished next collection. Recorded
behavior loss rose from 0.00001475 at update 50 to 0.00504692 at update 125, then
0.00243949 at update 126. Replay samples and visited states changed throughout
training, so this is not a fixed-dataset checkpoint comparison or a task-outcome
measurement. The [checkpoint and retained-coverage audits](validation/extract_stereo_replay_model125_artifacts.json)
preserve teacher identity, saved counts, distribution scale and the exact scalar
snapshot prefixes.

That extraction run was deliberately interrupted with SIGINT before its time
cap, saving `model_interrupted.pt` after **127 completed updates**, rather than
the requested 192. The [final inspected plot](media/extract_stereo_replay127_interrupted_training.png)
and [snapshot](media/extract_stereo_replay127_interrupted_training.json) retain
the same 127 logged updates; no scalar was invented for the partially collected
next rollout. The checkpoint contains 32,512 optimized-rollout transitions and
184 further captures, with 4,064 optimizer minibatch steps. Every completed
rollout and partial capture still used positive teacher assistance. Thus there
is **no recorded unassisted training update** in this run. The
[interruption and artifact audit](validation/extract_stereo_replay127_interrupted_artifacts.json)
preserves the exact checkpoint, full console and run metadata, including the
shutdown warnings whose timestamps and cause are not established. Independent
physical evaluation remains separate from these training curves.
