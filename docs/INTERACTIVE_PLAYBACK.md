# Inspect a selected policy in one native Newton window

Interactive playback runs the selected policy through the same accepted
MuJoCo/FEM physics as training and evaluation. It opens a separate native Newton
OpenGL viewport showing the mirrored tissue surface and needle. This command is
for inspection and writes no evaluation report or success claim.

The desktop smoke test on NVIDIA GB10 completed 30 policy-controlled steps in
one physical world, exited normally, and displayed the pink FEM wound and curved
needle. It took 16.90 seconds including startup and screenshot capture; this is
not a throughput benchmark. The displayed frame below comes from the selected
exit student's `model_50.pt`, with no teacher guidance. These 0.5 simulated
seconds validate the viewport path, not completion of a suturing episode.
The [evidence manifest](validation/exit_student_native_viewport.json) records
checkpoint/source hashes, the [run log](validation/exit_student_native_viewport.log),
and the reproduction command.

![Native Newton viewport after 30 student-controlled physical steps](media/exit_student_native_viewport.png)

From a local desktop terminal with a working `DISPLAY`:

```bash
.venv/bin/python -m isaaclab_suturebot.play \
  --checkpoint logs/exit_stereo_guided192/model_50.pt \
  --controller student --stage exit
```

After installing the updated project, `suturebot-play` is the equivalent entry
point. The script requires the same valid eight-world scaling gate and validates
checkpoint stage, physics identity, student input contract, numerical policy
camera calibration, and checkpoint bytes. Only one world is shown and simulated
in this inspection command. Eight-world training and formal evaluation remain
available through their existing commands.

For a bounded viewport smoke test with a screenshot:

```bash
.venv/bin/python -m isaaclab_suturebot.play \
  --checkpoint logs/exit_stereo_guided192/model_50.pt \
  --steps 30 --screenshot outputs/playback/exit_viewport.png
```

The command stops at the first episode end, the optional control-step bound, or
window closure, whichever comes first. Without `--steps`, the episode timeout
still bounds the run: 12 simulated seconds normally, or 14 for extraction.
`--episode-seconds` can set another positive finite duration. A paused simulation
waits for the user to resume or close it. Ctrl-C closes the physical worker.
Worker logs go under `outputs/playback_workers/<process-id>/`.

The screenshot is the **last displayed native viewport**, including its current
interactive view. It is not a policy observation or a terminal-state certificate.
Capture is skipped if the window has already closed. The policy's recorded
stereo optics and image history are restored independently; orbiting, panning,
or zooming the native view does not move the policy cameras. Teacher checkpoints
can also be inspected with `--controller teacher`; they do not require stereo
rendering. The default stereo student still receives only its recorded image
groups, without teacher guidance at inference.

The initial viewport frames the accepted tissue/needle geometry and planned
needle sweep. Its camera remains farther than Newton's five-centimeter orbit
threshold and one-centimeter near plane. Mouse camera controls and simulation
pause remain available. The playback-specific controls hide the native reset
button, discard reset requests, and disable object picking/dragging. Ordinary
episode termination still uses the environment's normal reset path before the
inspection loop exits.

Single-world restriction is intentional: Newton 1.8's raw-triangle viewport path
does not apply the display-only world offsets used by rigid needle shapes.
Enabling eight worlds in that viewport without additional mesh bindings would
overlap the tissue pads. This restriction concerns interactive display only;
the independent multiworld stereo renderer has separate validation.

CPU tests cover camera bounds, reset-control suppression, bounded loops, window
closure, screenshot-array handling, checkpoint/camera restoration, and cleanup
on failures. The playback viewer retains Newton 1.8's native image-logger
callback instead of Isaac Lab's incompatible optional streaming-panel patch;
this override is local to playback. A native viewport update failure aborts
inspection instead of silently producing a black screenshot. The CPU tests do
not open an OpenGL window. After this compatibility fix, the full CPU suite
passed 562 tests and 224 subtests; two GPU/integration tests were deselected.
The earlier smoke produced a black viewport because of that callback mismatch
and is recorded as a failed attempt in the manifest. Only the corrected desktop
smoke above is working-GUI evidence. Other display configurations and multiple
interactive worlds have not been validated.
For headless inspection, continue using formal evaluation's `--video` option.
