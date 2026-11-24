# Isaac Lab integration

The default tasks are `Isaac-SutureBot-Grasp-State-v0` and
`Isaac-SutureBot-Grasp-Stereo-v0`. They use the same physical scene and reward;
the first supplies privileged state for a PPO teacher, and the second supplies
stereo images for distillation into a student. See the [training workflow](../README.md).

## Physics lifecycle

`SutureEnv` calls Isaac Lab's `DirectRLEnv` constructor. Its
`NewtonCfg(solver_cfg=SutureSolverCfg())` selects `NewtonSutureManager` through
the `solver_cfg.class_type` extension hook. The manager constructs
`SutureWorkerSolver`, a Newton `SolverBase` adapter.

Each Isaac Lab physics step dispatches bounded actions to one independent
`ParallelSutureScenes` worker per environment. Each worker advances MuJoCo rigid
bodies, custom FEM tissue and ANCF thread, with their coupled contacts. The
needle is a separate dynamic body: jaw contact transmits the gripper's motion;
there is no fixed needle attachment. One distal gripper receives the action,
and the second has fixed control targets. Full robot-arm articulation, thread
eyelets, and knot tying are outside this task. The physical assumptions and
contact limits are in [PHYSICAL_GRASP_PHYSICS.md](PHYSICAL_GRASP_PHYSICS.md).

Accepted tissue positions and velocities and every rigid body's pose and
velocity are copied into Isaac Lab's canonical Newton model. This model is a
render/query mirror; another physics solver does not integrate it. Native GUI
inspection places needle and tool CAD on the corresponding independent body
mirrors. It displays the active tissue region; the separate stereo renderer
also displays the full tissue exterior and physical thread.

Host IPC requires eager execution. Keep `decimation=1`, Newton
`num_substeps=1`, and `use_cuda_graph=False`. The control interval is 1/60 s;
`worker_substeps=4` sets the outer physical substeps. Physical-grasp workers
also subcycle native MuJoCo contact within each outer step. This is process
parallelism, with independent state, contact history and reset ownership for
each scene. It is not one batched FEM solve.

The locked environment uses Python 3.12 and explicitly overrides Isaac Lab's
Newton dependency to 1.8.0. Builder compatibility ranges required by this
Isaac Lab revision are supplied locally in the task. No installed dependency
is patched.

## Actions and observations

| Interface | Physical-grasp task |
| --- | --- |
| Action | 7 normalized values: gripper Cartesian target increments, then jaw-opening increment |
| `policy`, `critic`, `teacher_state` | 72 privileged values per environment |
| `proprioception` | 20 commanded-pose, commanded-jaw, previous-action and stage values |
| `stereo_rgb` | Float32 `[N,12,144,192]`, scaled to `[0,1]`, with two stereo frames |

Zero action holds actuator targets. The final action opens the jaws when
positive and closes them when negative. Actual needle, gripper and jaw states
remain independent. See [PHYSICAL_GRASP_CONTROL.md](PHYSICAL_GRASP_CONTROL.md)
for the feature layout, scales and contact condition used by task success.

The default student actor receives only `stereo_rgb`. Channels contain the
previous left/right RGB pair followed by the current left/right pair.
`--student-inputs stereo-command` additionally supplies the 20 command values;
privileged state remains available to the teacher for supervision. History
advances once per control step, and a reset fills both frames from the new scene
for the selected environments, leaving other histories intact.

Before an automatic reset, the task copies metrics into `extras["suturebot"]`
and completed-world snapshots into `extras["suturebot_terminal"]`. Evaluation
uses these copies to preserve first-episode outcomes rather than interpreting
the returned reset observation as the terminal state.

## Stereo rendering and checkpoint identity

`StereoRenderer` uses Newton `SensorCamera` with an isolated render world per
physical scene. Left and right eyes have distinct optical poses and ray
bundles, observing the same accepted physical time. The surgical renderer
updates the full tissue exterior, independently moving needle/tool CAD and
thread from worker snapshots. It does not integrate another thread or attach
the needle to a tool at render time. Unsimulated tissue regions retain their
authored positions. The background and lighting are synthetic.

Images contain scene geometry, without recorded-video overlays, target
labels or event annotations. The default pair has a 6 mm baseline,
192-by-144 pixels per eye and `camera_distance_scale=0.65`.
[CAMERA_SAMPLING.md](CAMERA_SAMPLING.md) describes the camera controls.
`camera_source="recording"` uses the bundled fitted optical poses, intrinsics
and distortion at supported frame 4, mapped into the physical mesh's native
coordinates. This pair is nonrectified and is not independently measured
calibration; see [DATA.md](DATA.md).

Checkpoints record the control layout, camera, history and render appearance.
Physical-grasp surgical appearance is version 2. Legacy
`Isaac-SutureBot-State-v0` and `Isaac-SutureBot-Stereo-v0` tasks use
`free_needle`, with 6 actions, 43 privileged values and 17 command values.
These contracts are not interchangeable: a six-action policy must not be
relabeled as a physical-grasp policy. Runtime and asset checks also apply when
loading a checkpoint.

## Check a fresh installation

From the repository root, after [Docker setup](../docker/README.md):

```bash
./docker/run.sh --mps scale
./docker/run.sh --mps native
```

For a local environment:

```bash
uv sync --locked --extra isaaclab
scripts/with_mps.py .venv/bin/suturebot-scale --num-envs 8 --steps 120
scripts/with_mps.py .venv/bin/python scripts/check_native.py --gate outputs/scaling.json
```

The native check exercises eight environments, worker stepping, observations,
resets and stereo rendering, writing its own report and preview. A matching
scaling report is required before environment construction. See
[PERFORMANCE.md](PERFORMANCE.md) for gate scope, timing and MPS operation.
