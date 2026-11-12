# Isaac Lab and stereo rendering

The native tasks are `Isaac-SutureBot-State-v0` and `Isaac-SutureBot-Stereo-v0`.
`SutureEnv` calls the real Isaac Lab `DirectRLEnv` constructor. Its simulation
uses `NewtonCfg(solver_cfg=SutureSolverCfg())`, which selects
`NewtonSutureManager` through the same `solver_cfg.class_type` extension hook
used by the local ANCF/MuJoCo tire integration.

The manager constructs `SutureWorkerSolver`, a Newton `SolverBase` adapter.
Each ordinary Isaac Lab physics step dispatches the six bounded action values
to the concurrent Newton solver workers. Each worker runs the source physical
MuJoCo needle and custom FEM tissue solver, including contact, puncture history
and coupled reaction forces. Worker snapshots are copied into the canonical
Newton model's particles, needle bodies and joint coordinates. That model is a
render/query mirror; it is not advanced by a second approximate physics solver.

The worker adapter uses host IPC and requires eager execution. Keep
`decimation=1`, Newton `num_substeps=1`, and `use_cuda_graph=False`; configure the
actual physical solver substeps with `worker_substeps`. The source worker
solvers retain their own optimized kernels. This is process parallelism, not a
claim that all FEM worlds have become one GPU batch.

The source physical solver requires Newton 1.8.0; the tutorial's Isaac Lab
revision originally pins Newton 1.6.1. The project explicitly overrides that
dependency. The task's model initialization provides the six legacy
cloth/soft-body range lists that Isaac Lab's backend still reads from the
builder, with exact ranges for each tissue mirror. This compatibility code is
local to this task and does not patch either installed library.

The default stereo actor receives only `stereo_rgb` with shape `[N,12,H,W]`:
previous left/right RGB followed by current left/right RGB. Its two-frame history
provides image motion without exposing commanded poses or simulated state.
`--student-inputs stereo-command` adds the optional 17 commanded-pose/action/stage
values for comparison. Privileged state groups
`policy`, `critic`, and `teacher_state` have 43 values. The teacher and student
see identical physics. The custom manager preserves terminal metrics before
Isaac Lab resets a world; evaluation reads them from `extras["suturebot"]`.

`StereoRenderer` uses Newton 1.8's `SensorCamera` on one model containing an
isolated render world per physical worker. Both eyes use independent optical
poses and ray bundles, but the same accepted physical timestep. The renderer
updates tissue vertices, rigid needle poses and BVHs before rendering. It uses
the actual tissue triangle colors and needle capsule geometry. Camera pixels
do not contain recorded video, target labels, event flags or state overlays.

The default camera is a synthetic rectified pair with a 6 mm baseline and a
close oblique view of the selected wound. Its metadata explicitly identifies
it as synthetic. `camera_source="recording"` imports the fitted native left and
right optical pair from the bundled dVRK recording, preserving its
nonrectified relative orientation, intrinsics and distortion. The default
supported source frame is 4. These fitted poses are not independently measured
calibration. The task maps them back into the physical mesh's native coordinates
using the inverse of the bundled phantom placement transform. The selected
physical entry/exit pair remains the configured synthetic pair, and camera
registration is not evidence of sim-to-real accuracy.

Validation performed during development includes eight native Isaac Lab
environments, exactly one physical worker step per environment step, finite
rewards, timeout resets and stereo observations. Pixel tests check that needle
motion and tissue deformation change the images, the two eyes differ, and
changing one world leaves the other world's pixels unchanged.

To repeat the native lifecycle check after producing a current scaling report:

```bash
uv run --extra isaaclab python scripts/check_native.py --gate outputs/scaling.json
```
