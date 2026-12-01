# Docker

The image holds the locked environment of the task: Isaac Lab 3.0 on its Newton backend, the RTX renderer
(ovrtx), the browser stream (ovstream), the Vulkan loader and the Nsight Systems CLI, on CUDA 13 / Ubuntu 24.04 /
Python 3.12. It needs Linux with Docker, the NVIDIA Container Toolkit and a CUDA 13-compatible driver; it builds
natively for ARM64 (including DGX Spark) and x86-64. Run the scripts from the repository root.

## Build

```bash
git submodule update --init --recursive
./docker/build.sh
```

Rebuild after `pyproject.toml`, `uv.lock` or the solver's `pyproject.toml` change: the container refuses to start
when they differ from the image's. `./docker/build.sh -- --no-cache` rebuilds every layer.

## Run

`./docker/run.sh` opens the container with a menu of the task's commands: pick one by its number (for `play`, then the
checkpoint, the last of each training run, newest first), the picture of the scene (OpenGL with Enter, path-traced, or
none), and take the offered arguments with Enter or type your own. The container has no display: a picture is streamed
to http://localhost:8090. A shell follows the command, or an empty answer. In the shell the same commands are the
`suturebot` shortcut ([suturebot](suturebot)), and `suturebot` alone brings the menu back:

| `suturebot ...` | Runs |
| --- | --- |
| `train` | `isaaclab train --rl_library rsl_rl --task SutureBot-Needle-Insertion-dVRK --visualizer none` |
| `play` | `isaaclab play --rl_library rsl_rl --task SutureBot-Needle-Insertion-dVRK --visualizer none`, given `--checkpoint` |
| `zero` | `isaaclab zero_agent --task SutureBot-Needle-Insertion-dVRK --visualizer none` |
| `demo` | `python scripts/render_demo.py`: the scene's scripted procedure, path-traced as the endoscope sees it, or drawn in OpenGL with `--visualizer newton_gl` |
| `profile` | `nsys/profile.sh`: the task's steps under Nsight Systems (see [Profiling](#profiling)) |
| `test` | `python -m pytest -q` |

Arguments after the command go to the program it runs. `./docker/run.sh [OPTIONS] [COMMAND [ARGUMENTS...]]` runs one
command without the menu and the shell: a command of the table through `suturebot`, any other as it is.

```bash
./docker/run.sh demo --save_every 150
./docker/run.sh zero --num_envs 2 --max_steps 60
./docker/run.sh train --num_envs 16
./docker/run.sh play --num_envs 4 --checkpoint logs/rsl_rl/dvrk_needle_insertion_state/<run>/model_<iteration>.pt
./docker/run.sh profile --num_envs 16
./docker/run.sh --cpu test
./docker/run.sh -- python -c 'import torch; print(torch.cuda.get_device_name())'
```

Options: `--cpu` runs without the GPU, `--image TAG` selects another image (as does `SUTUREBOT_IMAGE`), and
`--platform linux/arm64|linux/amd64` its architecture; GPU runs need the native one.

## Browser stream

The container opens no window. The demo, and `train`, `play` or `zero` given `--visualizer newton_gl` or
`--visualizer newton_rtx`, render offscreen and stream their frames: open <http://localhost:8090> and click
Connect. The container shares the host's network for the page (8090), the WebRTC signalling (49100) and the media
(UDP 47998). The page is ovstream's example client, which the build downloads (NVIDIA Software License Agreement).

## Profiling

`./docker/run.sh profile` steps the task with random actions, as an untrained policy's: 16 environments, 25 steps
that start the task and compile its kernels, then 20 measured steps (`--num_envs`, `--warmup`, `--steps`). Nsight
Systems 2026.6.1, the version of the solver's image, captures only the measured steps.

- It annotates the functions listed in `nsys/functions.json`: the task's step and managers, and the solver's frame,
  needle-tissue coupling and step checks. Neither the task nor the solver holds profiling code.
- It resolves the kernels inside the solver's CUDA graphs one by one.
- `nsys/results/<date-time>/` holds the capture (`capture.nsys-rep`, for the Nsight Systems GUI), its log and the
  reports as CSV: the time of each function (`nvtx_sum`), the GPU time of the work each launched
  (`nvtx_gpu_proj_sum`), the kernels (`cuda_gpu_kern_sum`) and the CUDA calls (`cuda_api_sum`). The time of each
  function is printed at the end; it includes the functions it calls, so the times do not add up.

Nsight and its annotations slow the steps down. `./docker/run.sh -- python nsys/profile_task.py` measures the live
speed of the same steps without them.

`./docker/run.sh -- python nsys/profile_procedure.py --num_envs 16` is the many-world benchmark. It runs the solver's
scripted procedure in every environment for 720 frames (`--frames`) and prints, by stage of the procedure, the time
of the physics step and of the rest of a frame and the solver's trials, accepted steps and halvings, then each
world's end and its needle events; `--output FILE.json` writes the frames and the worlds. With `--bare` the same
worlds stand at the same places in a plain Newton model and the solver is stepped directly, without Isaac Lab's
environment and step. Run the two in turn, bare, Isaac Lab, bare: what the Isaac Lab run takes beyond the bare runs,
and beyond the difference between them, is what Isaac Lab costs.

## Files and caches

- The checkout is mounted at `/workspace`, so source edits are live; runs write as your user. Python is
  `/opt/venv/bin/python`; the host's `.venv` is not used.
- Kernel, shader and home caches persist under `.cache/docker/` (`SUTUREBOT_CACHE_DIR` moves them). The first run
  compiles GPU kernels and RTX shaders and takes longer.
