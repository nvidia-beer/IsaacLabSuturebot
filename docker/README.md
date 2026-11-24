# Docker

Run from the repository root on Linux with Docker, NVIDIA Container Toolkit,
and a CUDA 13-compatible NVIDIA driver. The image supports native ARM64
(including DGX Spark) and x86-64 builds. The launcher uses the same editable
source and persistent-cache workflow as the Isaac Lab reference devcontainer.

## Build and preview

The solver submodule must be populated. For a fresh checkout:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

For this existing working checkout, build its current source directly:

```bash
./docker/build.sh
./docker/run.sh --mps preview
```

The preview runs eight physical-grasp scenes with the FEM tissue, independent
MuJoCo needle, contacting thread, and both stereo views. PNGs and a JSON report
are saved under `outputs/docker/stereo/`; no desktop display is required.
The first run compiles GPU kernels and takes longer. This is a short physics
preview, not learned suturing.

## Live Newton viewer

From a local desktop terminal with `DISPLAY` and a readable `XAUTHORITY` cookie:

```bash
./docker/run.sh --gui view
```

The viewer starts with one physical scene, including the full tissue pad,
tools, needle, and thread. No checkpoint, training, or scaling report is needed
for this one-scene inspection. Validate the motion here before scaling:

```bash
./docker/run.sh --mps scale
./docker/run.sh --gui --mps view --num-envs 8
```

Multiple scenes require a matching `outputs/docker/scaling.json`. Re-run `scale`
after physics, asset, dependency, or scene-count changes; its scene count must
be at least eight and no smaller than the requested viewer count.

The default is four coupled physics substeps per 1/60-second control frame.
To try two substeps in one scene:

```bash
./docker/run.sh --gui view --substeps 2
```

Two substeps is an experimental setting. It increases the nominal physics
timestep; adaptive refinement may still split difficult intervals. Inspect the
full insertion before scaling. For multiple scenes, generate a separate report
with the same substep count:

```bash
./docker/run.sh --mps scale --substeps 2 \
  --output outputs/docker/scaling_substeps2.json
./docker/run.sh --gui --mps view --num-envs 8 --substeps 2 \
  --gate outputs/docker/scaling_substeps2.json
```

A four-substep gate cannot validate a two-substep scene. The regular scaling
report and training configuration continue to use four substeps.

The tools use 24 cm shaft collision capsules, with visible CAD shortened to
match. Each shaft pivots about a fixed port from the registered SutureBot
recording layout, with ±50 mm axial insertion/retraction about a nominal
180 mm depth. The registration is estimated, not measured robot calibration.
Shaft roll, wrist pitch/yaw, and the jaws remain articulated. Inverse kinematics maps the procedural needle arc to joint targets;
finite-force actuators move the joints while jaw contact carries the needle.

The controller briefly settles the jaws and follows one insertion arc. Once the
needle is embedded with at least 1 mm engagement and has not exited, it pauses
the arc, lifts 0.5 mm along the entry normal, holds briefly, and returns before
continuing. The lift takes two seconds (0.75 up, 0.5 hold, 0.75 down). Only the
grasper targets move; contact determines the needle and tissue response. It
holds the final arc target and stops advancing on sustained grasp loss. **Reset** restarts
the physical scene and controller. The second tool stays parked. Needle–tissue
and thread contacts are implemented; direct jaw/shaft–tissue pressing and
pinching are not implemented yet.

For stationary inspection, use `--controller hold`. `--speed 0.003` controls the
arc speed in metres/second and `--settle-seconds 0.5` the initial settling time.
`--lift-height 0` disables the lift; values up to `0.002` metres are accepted.
The integration viewer uses the solver package's shared controller. Benchmarks
keep its default lift height of zero to preserve their insertion-only workload.
These are scripted commands, so no training is needed. `play` remains available
for a trained policy. Reaching the commanded arc endpoint does not itself prove
successful insertion; the console reports actual needle entry/exit counts.

Press **Space** to pause or resume, **.** to step once while paused, and
**Escape** to close. Use the mouse to navigate the scene.

`--spacing 0.45` sets the display grid spacing in metres (the default); it
does not change the simulated positions. Use `--steps` to close after a fixed
number of physics steps. `--screenshot` requires `--steps` and saves the final
viewer image:

```bash
./docker/run.sh --gui view --steps 600 \
  --screenshot outputs/docker/view/scene.png
```

## Validate and train

```bash
./docker/run.sh --mps scale
./docker/run.sh --mps native
./docker/run.sh --mps train --mode teacher --stage approach --num-envs 8 \
  --iterations 100 --output logs/docker/approach_teacher
```

`scale` must pass all eight-scene checks before training. It writes
`outputs/docker/scaling.json`; multi-scene `view`, `native`, `train`, and `play` use that gate.
Container Python and runtime identity can differ from the host, so the host's
`outputs/scaling.json` is kept separately. Re-run scaling after physics, asset,
or dependency changes. The launcher keeps the hostname stable between runs.

`--mps` runs the Python launcher in [`scripts/with_mps.py`](../scripts/with_mps.py),
sharing GPU execution between workers. The NVIDIA container runtime must expose
both MPS executables; the launcher fails explicitly if they are absent. Omit `--mps` to run without MPS.
No GPU compute mode or pre-existing host MPS daemon is changed. Ctrl-C reaches
the application and the wrapper cleans up its owned workers and daemon.

Train and evaluate your own policies with these commands. Checkpoints must
match their stage, control mode, solver sources, and runtime. Keep periodic
checkpoints with the adjacent `run.json` metadata.

## Shell and GUI

```bash
./docker/run.sh shell
./docker/run.sh -- python -c 'import torch; print(torch.cuda.get_device_name())'
./docker/run.sh --cpu -- pytest -q -m 'not integration and not cuda'
```

Inside the shell, use `python`, `pytest`, or `suturebot-*` directly. Python lives
in `/opt/venv`; do not invoke the host `.venv/bin/python`. Dependencies are
already installed, including the `isaaclab` extra and development tools.

For a GUI, run from a local desktop terminal with `DISPLAY` and a readable
`XAUTHORITY` cookie (X11 or Xwayland):

```bash
./docker/run.sh --gui shell
# After training a checkpoint in this container with a matching gate:
./docker/run.sh --gui --mps play --controller teacher --stage approach \
  --checkpoint logs/docker/approach_teacher/model_final.pt
```

`play` opens one native Newton inspection window for a trained policy. Use
`view` above to inspect procedural scenes without a checkpoint. Stereo preview
and training run headlessly. X11 sockets and the authorization cookie are
mounted read-only; this setup does not change `xhost` access. Remote SSH X11 and
native Wayland-only sessions are not supported by this launcher.

## Files, caches, and rebuilds

- The checkout is mounted at `/workspace`; Python source edits are live.
- Runs use your UID/GID, so output files belong to you. Shared memory is 16 GiB.
- Python dependencies stay inside the image at `/opt/venv`. The host `.venv`
  is neither used nor changed. The entrypoint checks root dependency metadata
  and the solver's `pyproject.toml`; rebuild if they change.
- GPU/compiler caches and the container home persist under `.cache/docker/`.
  Set `SUTUREBOT_CACHE_DIR` to use another directory. These are excluded from Git
  and the Docker build context, together with outputs and checkpoints.
- Set `SUTUREBOT_IMAGE` or pass `--image TAG` to both build/run scripts to select
  another image. `build.sh -- --no-cache` forces a dependency rebuild.
- `--platform linux/arm64` or `linux/amd64` selects an architecture. GPU execution
  needs a native image; CPU emulation is not a GPU portability solution.

This is the project's locked **Newton backend of Isaac Lab 3.0**, built on
CUDA 13 / Ubuntu 24.04 / Python 3.12. It does not install the separate Isaac Sim
Kit application. No host dataset path is needed for the bundled simulation;
external recording/dataset mounts are not added automatically.

See the official [NVIDIA Container Toolkit GPU options](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)
and [uv Docker guide](https://docs.astral.sh/uv/guides/integration/docker/)
for the underlying runtime and environment conventions.
