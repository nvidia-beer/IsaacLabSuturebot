# IsaacLabSuturebot

An Isaac Lab environment for one needle entry/exit through tissue, observed by
left and right stereo cameras. MuJoCo simulates the rigid needle and distal
dVRK tools; custom Newton solvers handle FEM tissue and the physical thread.

Project structure follows [IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial).

<p align="center">
  <img src="docs/media/stereo_left.png" width="384" alt="Left camera view of the simulated dVRK tools, needle, thread, and tissue">
  <img src="docs/media/stereo_right.png" width="384" alt="Right camera view of the simulated dVRK tools, needle, thread, and tissue">
</p>

*Stereo rendering example at 192×144 per eye. Use `preview` below to render your current checkout.*

## Setup

Requires Linux ARM64 or x86-64, Docker with NVIDIA Container Toolkit, and an
NVIDIA GPU with a CUDA 13-compatible driver. Run from this repository:

```bash
cd /home/beer/Dev/Robotics/IsaacLabSuturebot
./docker/build.sh
```

The physical solver is a Git submodule at `third_party/newton-solver-suturebot`,
using [the remote repository](https://github.com/nvidia-beer/newton-solver-suturebot).
For a fresh checkout, initialize it before building:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

The submodule URL uses GitHub SSH. Current local development changes in this
checkout and its submodule must be committed before a fresh clone includes them.

## Run

```bash
# Start with one procedural insertion scene (local desktop; no training)
./docker/run.sh --gui view

# After checking one scene, validate and view eight independent scenes
./docker/run.sh --mps scale
./docker/run.sh --gui --mps view --num-envs 8

# Check Isaac Lab stepping, stereo observations, and resets
./docker/run.sh --mps native

# Render the current scene from both cameras
./docker/run.sh --mps preview
```

The first run compiles GPU kernels.

| Command | Output |
| --- | --- |
| `scale` | `outputs/docker/scaling.json` |
| `view` | Interactive Newton window; one physical scene by default |
| `native` | `outputs/docker/native/report.json` and `stereo.png` |
| `preview` | `outputs/docker/stereo/initial.png`, `final.png`, and separate eye images |

Open the newly generated preview:

```bash
xdg-open outputs/docker/stereo/final.png
```

The live viewer shows the full tissue pad, tools with 24 cm shaft capsules,
needle, and thread. The trocar positions come from the bundled SutureBot
recording registration: the tools approach the wound from opposite sides.
Each shaft passes through its fixed trocar pivot and can
slide in and out, pivot, and roll. Wrist pitch/yaw and the jaws are articulated;
the visible parts follow their actual physical bodies. Gold rings mark the fixed
trocar points; they are visual guides.

By default, a procedural controller uses the Newton example's needle arc between
the original entry/exit labels from the bundled `tissue3_215300` recording.
The labels are transformed into the tissue's native coordinates, keeping the
stitch in the same workspace as the recorded trocar layout. Inverse kinematics
converts the desired gripper pose into joint targets, and
finite-force actuators move the joints. Jaw contact carries the independent
rigid needle, which can slip or be released. No checkpoint or training is needed.
The initial needle bite is a demonstration setting, not a recorded grasp;
see [physical grasp control](docs/PHYSICAL_GRASP_CONTROL.md) for its orientation
and custom insertion points.
Press **Space** to pause, **.** to advance one step while paused, and **Escape**
to close; use the mouse to navigate. See [viewer options](docker/README.md#live-newton-viewer)
for display spacing and screenshots.

Use `--controller hold` for stationary inspection. The controller settles the
grip, follows one insertion arc, then holds its final target. It stops advancing
if the grip is lost; **Reset** restarts all scenes. The second tool holds a parked
pose. A learned policy for control from stereo images can be trained later and
run with `play`. Needle–tissue and thread contacts are implemented; direct
jaw/shaft–tissue pressing and pinching are still missing.

The right tool (PSM1) is the **Large Needle Driver** that carries the needle;
the left tool (PSM2) is **DeBakey forceps**. The LND uses source CAD and the
DeBakey shape is estimated from photographs. Both use simplified physical
capsule jaws. The registered trocar layout is an estimate, not measured robot
calibration; see [model dimensions and limits](docs/PHYSICAL_GRASP_PHYSICS.md).

For the real procedure, see the [SutureBot demonstration video](https://suturebot.github.io/)
and [paper, Section 2.1](https://suturebot.github.io/static/SutureBot_NeurIPS_2025.pdf).
The recordings include pickup, handoff, insertion, release/regrasp and pull-through.
This viewer demonstrates one procedural insertion from an already held needle;
the second tool stays parked.

Display synchronization (VSync) is off by default because a slow or inactive desktop can block the physics loop while waiting to present a frame. Add `--vsync` to `view` if you want it.

A single-scene `view` needs no scaling report. Before viewing multiple scenes,
run `scale` with at least that many scenes (minimum eight). Re-run it after
changing physics, assets, dependencies, or scene count. The native check and
training also require a matching scaling report.

### Why use MPS?

Each simulation scene runs in a separate Python worker process. We use
[NVIDIA CUDA Multi-Process Service (MPS)](https://docs.nvidia.com/deploy/mps/latest/index.html)
to let these workers overlap their GPU calculations. This can speed up simulation
when individual scenes leave some of the GPU unused.

With `--mps`, Docker calls [scripts/with_mps.py](scripts/with_mps.py). The Python
launcher starts a private MPS service, launches the simulation, and handles
Ctrl-C and cleanup. It stops the workers before shutting down the service.
The printed MPS pipe path connects the workers to that service. MPS is optional;
omit `--mps` to run without it.

### Measure insertion speed

Run the same single entry/exit procedure without training or a viewer:

```bash
./docker/run.sh -- python scripts/benchmark_insertion.py --output .cache/performance/insertion.json
```

The report checks that physical entry, exit and the held-grasp arc complete.
`performance.loaded_window` measures frames 102–269 of the 360-frame run,
including control, physics and normal observations. Initialization and early
kernel compilation are outside that window; newly reached branches can still
compile, so repeat the run with the persistent Docker cache for comparisons.
This is simulation throughput, not the viewer's drawing FPS. The default
window measures sustained insertion; use `--capture-start 90` to include the
earlier first-contact transient. Keep physics settings and the measured window
identical in both comparison runs. Add `--pool` to include worker communication,
or `--annotate` for Nsight NVTX
ranges when the optional solver `profiling` extra is installed. Profiling adds
overhead; measure speed separately without it. Reports stay under ignored
`.cache/`.

The report also records graph captures/replays, native state transfers and
thread updates. Window counter deltas help distinguish reused work from new
captures. Missing or `null` counters mean unavailable; zero means measured zero.

See [parallel simulation and benchmarking](docs/PERFORMANCE.md) for scene-count
comparisons and optional independent procedural collection.

## Container shell

```bash
./docker/run.sh shell
./docker/run.sh --gui shell
./docker/run.sh --help
```

`--gui` enables local X11 access for applications launched inside the shell.
The checkout is mounted at `/workspace`; Python lives at `/opt/venv/bin/python`.
Source edits are live and generated files belong to your user. Rebuild after
changing dependencies. See [Docker usage](docker/README.md) for options.

## Environment

- The viewer starts with one scene; parallel workers have independent rigid, tissue, and thread state.
- The needle is held through jaw contact and can slip or be released.
- Seven controls set a gripper pose target for joint IK and adjust jaw opening.
- Stereo views are rendered from the current physical state at 192×144 per eye.
- One fixed entry/exit pair; the scene starts with the needle already held.
- Pickup/handoff, thread pull-through, and knot tying remain unfinished.
  The thread has no puncture eyelets yet.

## Layout

```text
docker/                              container build and launch scripts
src/isaaclab_suturebot/               environment, rendering, and policy tools
scripts/                             setup checks, previews, and utilities
tests/                               automated checks
third_party/newton-solver-suturebot/   physical solver and bundled assets
docs/                                implementation and usage guides
```

See [controls](docs/PHYSICAL_GRASP_CONTROL.md),
[physics](docs/PHYSICAL_GRASP_PHYSICS.md),
[cameras](docs/CAMERA_SAMPLING.md), and
[Isaac Lab integration](docs/ISAACLAB_INTEGRATION.md) for details.

License: Apache-2.0. See [third-party notices](THIRD_PARTY_NOTICES).
