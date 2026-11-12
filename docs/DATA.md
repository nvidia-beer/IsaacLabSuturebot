# Stereo recording and one insertion/exit pair

`python -m isaaclab_suturebot.data --image-size 192 108 --output recording-report.json`
inspects the solver submodule's bundled `tissue3_215300` recording. No source-dataset
checkout or preparation environment is required. The locator discovers the installed
`newton_solver_suturebot` package, so moving the repository does not break asset paths.

For the original videos and CSVs, optionally add:

```bash
--dataset-episode /home/beer/Dev/MSc/SutureBot/data/tissue_3/2_needle_throw/20250428-215300-489212 --hash-videos
```

The inspection reads the episode and reports its two stereo streams, CSV frame count,
timestamps and two clicked points. When `ffprobe` is installed it also checks video
frame counts. It never modifies the dataset. Video hashing is optional.

## What is measured and what is estimated

The episode has 601 source frames at nominal 30 Hz. `left.mp4` and `right.mp4` are
960 × 540 endoscope views. `psm1.mp4` and `psm2.mp4` are 640 × 480 wrist cameras,
which are additional reference views, not the stereo policy inputs. The raw CSV
contains nanosecond timestamps, Cartesian poses, joint measurements and setpoints.
Use its nonuniform timestamps, not `index / 30`, to align motion with images.

The bundled `fem_dvrk` example replays measured tool kinematics on a static phantom.
It does not simulate contact, tissue deformation or suturing. Its prepared JPEGs
are resized real video pixels. Its overlays combine those pixels with a model render.
Neither image source is a closed-loop synthetic observation: a policy observation
must render the current simulated needle, tools and deforming tissue from both eyes.
The bundled dVRK replay deliberately excludes needle/thread geometry; these remain
visible only in its source video. A separate physical scene must supply them.

Camera poses and intrinsics are image-based fitted estimates. The default recording
explicitly has `alignment.accepted = false` and
`absolute_metric_accuracy_validated = false`. Its fitted baseline is about 7.60 mm.
The pair is **not rectified**: the two estimated rotations differ, so a rectified
stereo assumption is incorrect. Earlier source-project calibration notes describe
another estimate; they must not be substituted for this prepared bundle's matrices.

`camera_transform(name, frame)` returns **T_world_from_camera_cv** with column vectors,
CV axes (+X right, +Y down, +Z forward), metres and a Z-up world. These are optical
camera poses, not tool or dVRK base poses. To use Newton's GL camera convention,
multiply the camera rotation on the right by `diag(1, -1, -1)`.
The recorded camera/phantom world must be transformed consistently if the training
scene uses another origin. Full camera matrices must be used; assuming a shared
principal point or simply shifting one eye by an arbitrary baseline changes the view.

Intrinsics resizing follows the prepared image pixel-center convention:

```text
fx' = sx * fx                    fy' = sy * fy
cx' = sx * (cx + 0.5) - 0.5     cy' = sy * (cy + 0.5) - 0.5
```

Distortion coefficients are preserved. The default endoscope coefficients are zero;
the generic reader does not silently discard nonzero distortion in another recording.
`load_recording()` enforces left/right order and rejects placeholders, nonfinite or
improper camera transforms, inconsistent timestamps and explicitly invalid bindings.
Only common valid frames are usable (4–600 for the default recording).

## One material point pair

`point_labels.json` carries one insertion point and one exit point from the final
left-eye image. Original source pixels are `(510.47, 214.79)` and `(485.69, 290.15)`.
They are static annotation labels, not measured contact times. The prepared world
coordinates are approximately `(0.039511, -0.040200, 0.002637)` and
`(0.038264, -0.045459, 0.002814)` metres, both on Region01. Their separation is about
5.41 mm. These are estimated surface locations conditional on the fitted calibration.

The **default physical training scene uses a different, synthetic single pair**:
entry XY `(0.030, -0.040)` and exit XY `(0.030, -0.048)` metres, projected onto
Wound 1 by the physical scene builder. This convenient 8 mm pair is selected in
`SutureSceneConfig`; the dataset inspection utility does not automatically replace
it with the recorded pair. Thus the default training run is not a reproduction
of the annotated demonstration. The recording also applies a fitted rigid phantom
translation, while physics uses its own reference geometry. Reusing a recorded
pair requires matching the region vertex indexing and applying the same world
transform consistently to tissue, labels and both cameras. Comparing the default
simulator pair directly to the raw clicked pixels would be incorrect.

Each point includes a triangle index, three region-local reference vertex indices,
and barycentric weights. Keep that binding when tissue deforms:

```python
from isaaclab_suturebot.data import load_recording

recording = load_recording()
entry, exit_point = recording.points
entry_world = entry.position_from_vertices(region_world_vertices)
K_left = recording.camera_intrinsics("left", (192, 108))
T_left = recording.camera_transform("left", 4)
```

Supply the full vertex array of the same region, preserving its index order. If a
physics preprocessing step changes vertex numbering, construct and validate an explicit
mapping before reusing the binding. The reader's validation is structural; it does
not certify calibration, tissue correspondence or geometric identity. Source-report
limitations and projection residuals are retained in the exported JSON.

## Inspection performed

The original left, right, PSM1 and PSM2 videos were decoded at exact frames
4, 150, 300, 450 and 600. All 20 sampled images were visually inspected in contact
sheets, along with the full-size final left image and the bundled `fem_dvrk` preview.
The stereo source images show the same tissue slit, two tools, a curved needle and
thread from distinct eye viewpoints. The wrist views show these from different
moving perspectives. This was a sampled visual inspection, not a claim that every
video frame was inspected or that calibration was independently validated.
The existing replay also passed a 12-frame CPU smoke test with `--viewer null --test`.

Source demonstrations retain the bundled dataset provenance (CC-BY-4.0); reused dVRK
CAD assets retain their own bundled licenses. No original videos are copied into this
repository by the inspection command.
