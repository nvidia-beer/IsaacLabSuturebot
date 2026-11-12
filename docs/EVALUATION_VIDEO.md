# Learned student evaluation video

The [earlier learned entry/exit clip](media/exit_stereo_guided192_50.mp4) shows the
historical `model_50.pt` camera student completing **8/8 canonical first episodes**
without a teacher or reference controller. Open it locally:

```bash
xdg-open docs/media/exit_stereo_guided192_50.mp4
```

The fresh [recorded evaluation](validation/exit_stereo_guided192_50_video.json)
again completed all eight exits at control step 217, with no failures or
timeouts. It took 70.18 seconds including startup, video encoding and cleanup.
The 188 KiB clip has 109 sampled input frames at 30 fps (3.633 seconds), followed
by a two-second real-outcome slate. Physical episodes lasted 217/60 = 3.617
seconds; sampling and the appended slate explain the different playback length.
It displays eight worlds, each with current left/right 192×144 images. It is
the held-needle entry/exit primitive, not an articulated robot, full needle
extraction, or thread handling. The later final checkpoint from this same run
failed; this video identifies the separately validated earlier checkpoint.
Separate blank-image and swapped-eye evaluations each completed 0/8 exits,
supporting image and eye-order sensitivity in this scene; they do not establish
generalization or metric depth estimation. See the
[ablation reports](validation/exit_stereo_guided192_50_ablations.json).

The [representative contact sheet](media/exit_stereo_guided192_50_contact_sheet.png)
shows world 0 stereo crops at control steps 0, 54, 108, 162 and 216, enlarged
twofold, plus the actual all-world outcome slate. The images were extracted
from the saved MP4; no additional physics or renders were produced. The
[artifact manifest](validation/exit_stereo_guided192_50_video_artifacts.json)
records the exact video/report/image hashes, source frame indices and crop.
The last sampled image precedes the terminal action; the task result comes from
the report, not a claim that the picture alone proves a precise material event.

A second [recorded clip](media/exit_stereo_replay179_video.mp4) shows the now-recommended
179-update replay continuation completing **8/8 canonical exits at step 198**.
Its [report and terminal audit](validation/exit_stereo_replay179_video_audit.json)
record entry errors of 46.95–48.20 µm and exit errors of 36.77–37.55 µm.
The clip contains 99 sampled frames (3.3 seconds) plus a two-second outcome slate.
The [contact sheet](media/exit_stereo_replay179_video_contact_sheet.png) shows
world 0 before steps 0, 48, 98, 148 and 196, plus the actual slate. These are
pre-action images; the last sample precedes the terminal action. Separately
captured accepted terminal states retain 5.514–5.518 mm of engaged needle track,
so this is **entry/exit, not full extraction**. The
[artifact manifest](validation/exit_stereo_replay179_video_artifacts.json)
binds the exact video, checkpoint, report, contact sheet and extraction script.
Matched replay179 [blank/swap evaluations](validation/exit_stereo_replay179_ablations.json)
subsequently completed 0/8 exits: blank inputs timed out at step 720, while
swapped eyes produced task failures at steps 34–35. Neither intervention produced
an accepted entry or exit. This supports image and eye-order sensitivity in the
fixed scene, without a metric-depth claim. Replay179 also passed **8/8 at both
0.1 mm and 0.3 mm reset amplitudes** and is now the recommended entry/exit
checkpoint. See [the matched reset tests and their limits](RESET_VARIATION.md).

```bash
xdg-open docs/media/exit_stereo_replay179_video.mp4
```

Student evaluation can save the stereo observations already supplied to the
policy, alongside the ordinary first-episode report:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller student --stage exit \
  --checkpoint logs/exit_stereo_replay192_from50/model_interrupted.pt \
  --output outputs/exit_stereo_evaluation.json \
  --video outputs/exit_stereo_evaluation.mp4 \
  --trace-output outputs/exit_stereo_evaluation_trace.npz
```

Keep the checkpoint's adjacent `run.json` when copying it. Use a
compatible, separately evaluated student checkpoint for other stages.
The option is restricted to `--controller student`, which already renders images.
It does not render an extra camera view, advance physics, or expose privileged
state to the policy. Without `--video`, evaluation behavior is unchanged.
`ffmpeg` with its `libx264` encoder and the existing Pillow dependency are required;
encoder availability is checked before launching the simulation.

The video samples the **actual post-ablation policy input before each action**,
every two control steps, starting with step zero. It shows the newest left RGB
and right RGB from the temporal observation; older history frames remain policy
inputs but are not displayed. At a 60 Hz control rate the encoded rate is 30 fps.
The normalized image values are rounded back to RGB bytes at native eye resolution.
Labels are drawn outside the image panes, and H.264 introduces ordinary lossy
compression. The video is a visual record, not a bit-exact archive of policy tensors.

`--stereo-ablation blank` records the blank images actually seen by the policy.
`--stereo-ablation swap` records the swapped eye slots actually seen by the policy.
The caption identifies checkpoint filename, stage and ablation. “LEFT input” and
“RIGHT input” refer to the policy's slots, so their physical camera origins are
reversed in a swap experiment. No diagnostic labels are passed into the policy.

Each world contributes only its first episode. When a world completes, its pane
holds the last sampled **pre-action** view and is labeled with its first success,
failure or timeout and terminal control step. Automatic-reset images never replace
that pane. The held image may precede termination by up to two control steps; it
is **not an exact terminal-state render**. Other worlds continue until their first
episodes complete or the evaluation loop ends. A two-second final slate lists the
real per-world outcomes, including incomplete episodes, without displaying a
new simulation state. It adds presentation time after the sampled simulation video.

The evaluation JSON's `video` section records the MP4 SHA-256, total frame count,
sample count and indices, fps, control timestep, final-slate duration, last sampled
step per world, first-episode outcomes and these sampling/holding conventions.
The enclosing report records exact checkpoint identity, calibration, environment
configuration and physics provenance. Optional numerical traces retain their
existing pre-action/post-step conventions and include the video metadata.

Encoding uses a private temporary directory beside the destination. The MP4 is
published atomically only after ffmpeg exits successfully. Encoding or evaluation
exceptions terminate and reap the encoder and remove unpublished temporary files;
an existing destination is preserved on failed replacement. Video encoding adds
CPU and transfer overhead to wall-clock performance measurements.

CPU tests check current-eye channel order, actual blank/swap inputs, held first
episodes across later reset observations, failure cleanup, and a short real MP4
encode when ffmpeg is available. Those tests establish the recording contract;
only a physical learned-policy evaluation can establish task success.
