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
[the selected student](EXPERIMENTS.md#selected-image-only-stereo-entryexit-checkpoint)
and [the later collapse](EXPERIMENTS.md#guided-stereo-exit-later-training-collapse).
The JSON retains the snapshot timestamp and exact event prefixes. Regenerate
the figure when inspecting a different or subsequently extended run.
