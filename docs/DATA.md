# Recording data and material point bindings

The solver submodule bundles the prepared `tissue3_215300` recording. The data
utility locates it through the installed `newton_solver_suturebot` package; an
original dataset checkout is optional. Run from the repository root:

```bash
.venv/bin/python -m isaaclab_suturebot.data \
  --image-size 192 144 --output outputs/new_recording_report.json
```

To inspect original videos and CSVs, add
`--dataset-episode /path/to/episode`. Optional `--hash-videos` records video hashes;
`ffprobe`, when installed, supplies video frame counts. The command reads the
dataset without modifying it. Use `--help` for a custom prepared recording path.

## Source data and calibration

The source episode contains 601 frames at nominal 30 Hz. `left.mp4` and `right.mp4`
are the 960 × 540 endoscope pair; `psm1.mp4` and `psm2.mp4` are additional wrist
views. Align images and measured motion using the CSV's nanosecond timestamps,
which need not be uniformly spaced.

The bundled `fem_dvrk` example replays measured tool kinematics on a static phantom.
Its prepared JPEGs contain real source-video pixels. This replay does not simulate
needle/thread contact or tissue deformation. Training observations instead render
the current physical scene independently through both cameras; source-video
overlays are not policy observations.

The recording's camera intrinsics, optical poses and phantom alignment are fitted
estimates. Its metadata explicitly records `alignment.accepted = false` and
`absolute_metric_accuracy_validated = false`. The fitted pair is **not rectified**;
preserve each eye's full matrix rather than replacing it with a baseline offset.
The exported report retains these provenance flags and point-projection residuals.

`camera_transform(name, frame)` returns `T_world_from_camera_cv`: column vectors,
metres, a Z-up world, and optical axes +X right, +Y down, +Z forward. Newton's GL
camera convention requires right-multiplying the rotation by `diag(1, -1, -1)`.
Tool or robot-base poses are not optical extrinsics. When moving from the recorded
world to native FEM coordinates, apply the inverse phantom placement consistently
to the cameras, tissue and labels.

Intrinsics resizing uses pixel centers:

```text
fx' = sx * fx                   fy' = sy * fy
cx' = sx * (cx + 0.5) - 0.5    cy' = sy * (cy + 0.5) - 0.5
```

The reader preserves distortion coefficients, enforces `left`, `right` order, and
rejects invalid transforms, timestamps and material bindings. The default recording
supports common camera frames 4–600; its default camera frame is 4.

## One insertion and exit pair

`point_labels.json` contains one pair annotated in the final left-eye image. These
are static labels, not measured puncture times. Their estimated surface positions
lie on Region01, about 5.41 mm apart, conditional on the fitted calibration.

The default physical task uses a **different synthetic pair**: entry XY
`(0.030, -0.040)` and exit XY `(0.030, -0.048)` metres, projected onto Wound 1.
`SutureSceneConfig` selects this 8 mm pair. Inspecting the recording does not replace
the task's targets or make the task a reproduction of the annotated demonstration.

Each recorded point carries a triangle index, three region-local reference vertex
indices and barycentric weights. Evaluate that binding on the deformed vertices:

```python
from isaaclab_suturebot.data import load_recording

recording = load_recording()
entry, exit_point = recording.points
entry_world = entry.position_from_vertices(region_world_vertices)
K_left = recording.camera_intrinsics("left", (192, 144))
T_left = recording.camera_transform("left", 4)
```

Supply the full vertex array for the same region and preserve its index order.
If preprocessing renumbers vertices, validate an explicit mapping before using
the binding. Structural validation does not establish physical registration or
calibration accuracy. See [camera configuration](CAMERA_SAMPLING.md) for fresh
simulated stereo previews.

Source demonstrations retain the bundled CC-BY-4.0 provenance. Reused dVRK CAD
assets retain their own bundled licenses. The inspection command does not copy
original videos into this repository.
