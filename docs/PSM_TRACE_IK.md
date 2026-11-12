# Offline PSM reachability of the successful needle trace

Three of 36 fixed grasp choices reached every one of the 227 recorded needle
poses within the original PSM1 joint limits. **Their shared grasp center also
passes inside the unchanged rest tissue pad**, so this study establishes no
physically usable grasp. It separates a solvable pose-kinematics problem from
the remaining grasp, clearance and robot-dynamics problem. The training
environment still controls a free needle with a finite Cartesian servo; this
diagnostic does not implement articulated suturing or full needle extraction.

The input is world 0 of the actual successful BC teacher evaluation, before any
PPO updates: `outputs/feedback_exit_bc_weighted_trace.npz`. Its SHA-256 is
`f12d1e94a1b6173125d9190112b674d73634ac5bd1420733b779ede7637fde9b`.
The diagnostic uses the accepted physical needle poses, not command targets or
a geometric reference trajectory. The trace contains pre-action samples through
the final transition; its final post-action terminal pose is absent. It represents
simulated motion, not measured dVRK motion.

## Fixed assumptions and method

The original bundled `suturebot_rig.usda` supplies the six PSM1 coordinates:
RCM yaw, RCM pitch, insertion, roll, wrist pitch and wrist yaw. PSM2, the jaw
coordinates and the rig's free needle remain at their authored coordinates.
Newton imports the original model into native CPU MuJoCo. Optimization calls
scratch-state forward kinematics only; it advances **zero physical steps**.

A fixed tool-to-needle transform places one selected centerline point at
`[0, 0.006, 0]` metres in the wrist-yaw body, before the manifest's 9.65 mm jaw tip.
The centerline tangent toward the needle tail aligns with tool +Z, the jaw hinge
axis; it lies transverse to the +Y jaw length and +X closing direction. A fixed
roll about tool +Z chooses the needle plane. The selected point lies at 0.25,
0.50 or 0.75 of the authored centerline length from tip to tail. These are
explicit geometric grasp assumptions. No jaw closure or contact-stability model
is implicit in them.

The rig and trace use the unchanged phantom-native world frame. No registration,
needle path, joint limit, or pose tolerance is fitted. The source rig's RCM
registration is approximate; its inertias, drives and collision proxies are
demonstration parameters. The historical manifest's recorded USD digest differs
from the actual packaged file; every report records both and hashes the files
actually used. All 36 reports used identical rig and needle bytes.

Each frame solves bounded six-dimensional pose IK using position and rotation
residuals. The first frame uses three deterministic initial roll seeds; subsequent
frames start at the previous solution. The test requires both position error
at most **0.1 mm** and orientation error at most **0.01 rad**. Failure of this
local numerical search is not proof of global unreachability.

## Complete prespecified grid

The table gives frames satisfying both tolerances, out of 227. All 36 candidates
completed, using one numerical thread and no GPU. The grid kept the 6 mm bite
distance, original limits and tolerances fixed throughout.

| Grasp roll, degrees | Fraction 0.25 | Fraction 0.50 | Fraction 0.75 |
| --- | ---: | ---: | ---: |
| -180 | 82 | 0 | 93 |
| -150 | 0 | 0 | 90 |
| -120 | 0 | 0 | 91 |
| -90 | 0 | 0 | 94 |
| -60 | 0 | 0 | 0 |
| -30 | 0 | 0 | 0 |
| 0 | 0 | 0 | 0 |
| +30 | 0 | 0 | 0 |
| +60 | 164 | 51 | 0 |
| +90 | **227** | 121 | 0 |
| +120 | **227** | 0 | 0 |
| +150 | **227** | 0 | 0 |

The predefined ranking selects fraction **0.25**, roll **+90 degrees**: most
in-tolerance frames, then lowest maximum orientation and position residuals.
Its largest numerical position residual is 5.78e-12 m and orientation residual
8.62e-10 rad. These values describe the optimizer's agreement with this model;
they do not imply physical or calibration accuracy. Maximum RCM axis error is
3.63 nm. The near-identical residuals of the three complete candidates do not
establish which is the best physical grasp.

| Coordinate | Imported limits | Smallest limit margin | Largest sampled coordinate rate |
| --- | --- | ---: | ---: |
| RCM yaw | ±0.6 rad | 0.5771 rad | 0.01568 rad/s |
| RCM pitch | ±0.6 rad | 0.5651 rad | 0.01120 rad/s |
| Insertion | -40 to +45 mm | 15.226 mm | 1.051 mm/s |
| Roll | ±π rad | 0.8895 rad | 0.34355 rad/s |
| Wrist pitch | ±1.1 rad | 0.05667 rad | 0.32160 rad/s |
| Wrist yaw | ±1.1 rad | 0.3181 rad | 0.27801 rad/s |

The largest angular increment between recorded frames is 0.00573 rad; the
largest insertion increment is 0.01752 mm. These finite differences show no
branch jump in the selected solution. They are not checks of actuator velocity,
acceleration, torque limits or tracking under load.

The [complete grid report](validation/psm_grasp_grid/grid.json) retains all 36
outcomes, and the [artifact index](validation/psm_grasp_grid/artifacts.json)
hashes every archived candidate report and the selected numerical trajectory.
The [selected report](validation/psm_grasp_grid/fraction0.25_roll+090.json) and
[numeric archive](validation/psm_grasp_grid/fraction0.25_roll+090.npz) include
desired/solved tool transforms and six joint coordinates at every sample.
Load the NPZ with `allow_pickle=False`; its embedded metadata states the frame
and unit conventions. Historical report paths identify the original run;
the archived files are located beside the artifact index.

## Negative grasp-clearance screen

The selected grasp center is inside the full undeformed pad for **55 of 227
samples**, control steps 172–226, at simulated times 2.867–3.767 seconds. Its
greatest distance to the rest surface while inside is **1.357 mm**. The three
complete IK solutions share this center trajectory because changing the tool
roll does not change which needle centerline point is grasped.

The [screening report](validation/psm_grasp_grid/rest_pad_screen.json) retains
every center position, nearest-surface distance and signed winding number.
It uses the closed full-pad surface: 97,489 vertices and 110,956 triangles,
with all phantom file hashes checked against the original physical trace.
This is a **negative screen against rest geometry**, not an exact collision
replay against deformed tissue or a model of the jaws. Being outside in this
test would not establish tool clearance either. The other 33 choices failed
some pose tolerances in this local search; no tested choice establishes both
kinematic coverage and a usable physical grasp.

## Reproduce and use the result

From the repository root, with the saved evaluation trace available:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PXR_WORK_THREAD_LIMIT=1 uv run --locked --extra isaaclab \
  python scripts/check_psm_trace_ik.py \
  --trace outputs/feedback_exit_bc_weighted_trace.npz \
  --grasp-fraction .25 --grasp-roll-degrees 90 --grip-distance .006 \
  --output outputs/psm_trace_ik.json

# Repeat the exact 36-choice grid, with a five-minute total CPU budget.
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PXR_WORK_THREAD_LIMIT=1 uv run --locked --extra isaaclab \
  python scripts/check_psm_grasp_grid.py \
  --trace outputs/feedback_exit_bc_weighted_trace.npz \
  --output outputs/psm_grasp_grid.json

# Screen the same grasp center against the full unchanged rest pad.
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PXR_WORK_THREAD_LIMIT=1 uv run --locked --extra isaaclab \
  python scripts/check_psm_grasp_clearance.py \
  --ik-report outputs/psm_trace_ik.json \
  --output outputs/psm_grasp_rest_screen.json
```

The smallest useful next step is to choose a grasp and tool arrangement that
also avoids tissue, or introduce a release/handoff before the near-tip grasp
enters material. Inspect actual jaw geometry before tracking a clear candidate
with finite joint drives in free space. No actual jaw collision test was
performed here, and the
saved policy trace does not contain per-frame tissue vertices, so it cannot
reconstruct the deformed tissue for an exact contact replay. A viewer based on
this archive must label its poses as offline IK and any rest tissue as static.

Only after clearance and joint-driven tracking are validated should a physical
grasp joint and the general MuJoCo/FEM coupling be added. That extension needs
reaction-force, reset, rejected-step and contact tests, followed by its own
eight-scene scaling evidence. The concrete integration work is listed in
[ARTICULATION.md](ARTICULATION.md). The current checkpoint is not a joint-control
policy, and this result neither requires nor rules out a later handoff/regrasp
for full extraction or thread handling.
