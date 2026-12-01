# SutureBot needle insertion

<p align="center"><img src="docs/media/recording_side_by_side.png" width="100%" alt="A dVRK endoscope image of a needle pickup beside the same moment of its measured motion, path-traced"></p>

*A dVRK recording's left endoscope image (left; a frame of the
[SutureBot dataset](https://huggingface.co/datasets/jchen396/SutureBot), CC BY 4.0, labelled) and its measured
motion path-traced with OVRTX (right), 5 s in.*

An Isaac Lab task that trains a dVRK needle driver to insert a curved needle through a phantom tissue pad, the
tissue insertion of [SutureBot](https://github.com/SutureBot/SutureBot) (NeurIPS 2025) up to the exit, before the
pull through: drive the needle in at a target entry and out at a target exit, across both walls of the wound. Each episode draws its own
entry and exit, as the paper's point labels mark them, and a state policy learns the task with PPO in the action
form of the paper's GR00T policies.

Every environment is one world of the scene of the solver's `fem_needle_grasp` example: FEM tissue, the needle
and the dVRK tools on MuJoCo Warp, and the suture thread. One `SolverSuture` from
[newton-solver-suturebot](https://github.com/nvidia-beer/newton-solver-suturebot) steps every world in 60 Hz
frames, four per environment step. The project follows the form of
[IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial).

| Needle insertion and extraction (`fem_needle_grasp`) | Tissue pinch (`fem_tool_tissue`) |
| --- | --- |
| <a href="docs/media/needle_grasp_rtx.mp4"><img src="docs/media/needle_grasp_rtx.gif" width="100%" alt="The needle driver driving the needle through the pad, path-traced"></a> | <a href="docs/media/tool_tissue_pinch_rtx.mp4"><img src="docs/media/tool_tissue_pinch_rtx.gif" width="100%" alt="The jaws pinching a ridge of the pad and lifting it, path-traced"></a> |

*The solver's examples path-traced with OVRTX: the needle driven through the pad, let go, taken by its tip and
pulled out with its thread; the jaws pinching a ridge of the pad and lifting it. The animations play in the
simulation's own time, 15 frames a second at 640×360; click one for its video, 60 frames a second at 960×540. Each
frame of the videos was rendered offline, physics included, in about 1.7 s (needle) and 1.0 s (pinch).*

## Project

The task is part of a suturing simulator that is to look and move like SutureBot, for policy evaluation, data
collection and reinforcement learning. Most of it does not depend on the robot. The CMR Versius comes first, as
trained policies can be evaluated on it at HQ; the early work uses the dVRK, whose five Cosmos-Surg-dVRK policies
and their real success rates benchmark how well success in simulation correlates with the real world.

| Stage | Levels | Here |
| --- | --- | --- |
| Needle pickup and handover | 0: rigid pad. 1: deformable pad, the demonstrated pickups: one jaw presses on the needle while the other moves under it, and the pad lets it roll into the gripper. 2: tissue caught between needle and jaws | Not yet: the insertion starts with the needle in the jaws |
| Needle insertion and extraction | 1: the pad stretches and its walls move as the needle pushes and pulls, missed insertions included. 2: tearing under load. 3: the thread moves with the needle and pulls through the pad | This task, the insertion up to the exit: the FEM pad moves with the needle (level 1) and the thread follows it through its track (level 3); no tearing |
| Knot tying | 1: a loose knot. 2: cinching it. 3: the wound's edges drawn together | Not yet; the solver's scripted procedure ties the thread as a stand-in for a knot, which narrows the wound |
| Visual fidelity | The Versius rendered well enough to co-train policies on simulated and real images; stretch goal: a policy trained only on real Versius data, evaluated in simulation without adaptation | The dVRK endoscope's view path-traced (above); the task's policy sees state |

The task runs on the dVRK. The solver's grasp scene also takes two Versius needle holders on the same ports
(`fem_needle_grasp --platform versius`). Evaluating the Cosmos-Surg-dVRK policies in simulation is still to do.

## Setup

Linux ARM64 or x86-64, Python 3.12, an NVIDIA GPU with a CUDA 13-compatible driver, and `uv`. The solver is a Git
submodule at `third_party/newton-solver-suturebot`; the project uses only the names that its package exports
(`tests/test_solver_imports.py`).

```bash
git submodule update --init --recursive
uv sync --locked --extra isaaclab
uv run pytest -q
```

Check that the task builds and steps before training:

```bash
uv run isaaclab zero_agent --task SutureBot-Needle-Insertion-dVRK --num_envs 2 --max_steps 60 --visualizer none
```

The first run compiles GPU kernels.

The Docker image holds the same environment with the RTX renderer and the browser stream. `./docker/run.sh` opens it
with a menu of the task's commands (`train`, `play`, `zero`, `demo`, `profile`, `test`), which its `suturebot`
shortcut also runs by name. See [docker/README.md](docker/README.md).

## Tasks

| Task | Inputs | Training |
| --- | --- | --- |
| `SutureBot-Needle-Insertion-dVRK` | Full state | PPO |

## Train

```bash
uv run isaaclab train --rl_library rsl_rl --task SutureBot-Needle-Insertion-dVRK --num_envs 16 --visualizer none
```

Checkpoints go to `logs/rsl_rl/dvrk_needle_insertion_state/`. Beside the episode rewards and terminations, the log
holds the curriculum's spread and, over the last 64 episodes, the success rate and the mean insertion and exit
errors in mm (`Curriculum/stitch_spread/...`).

## Evaluate

Play draws stitches from the full spread.

```bash
uv run isaaclab play --rl_library rsl_rl --task SutureBot-Needle-Insertion-dVRK --num_envs 4 --checkpoint /abs/path/to/model.pt --visualizer none
```

## Render

The demo runs the solver's scripted procedure in one environment, without a policy or training: it drives the
needle through the scene's stitch, lets go, takes it again and pulls it through. It path-traces each frame with
OVRTX as the endoscope of the dVRK recordings sees it:

```bash
./docker/build.sh
./docker/run.sh demo --save_every 150
```

Open <http://localhost:8090> and click Connect. The demo writes the USD stage it renders to
`outputs/render/stage.usda` and, every 150 frames, a frame beside it. `./docker/run.sh demo --visualizer newton_gl`
shows the same procedure in Isaac Lab's OpenGL viewer instead, which is faster and writes nothing.

The solver's own examples and the measured motion of a dVRK recording render the same way, each frame saved as a PNG
under `outputs/`:

```bash
./docker/run.sh python scripts/render_example.py fem_needle_grasp --num-frames 1860
./docker/run.sh python scripts/render_example.py fem_tool_tissue --contact swept --start-phase pinch --num-frames 0
./docker/run.sh python scripts/render_recording.py --recording tissue3_215248_pickup --camera left
```

- The stage holds a Newton model: the visible meshes on their bodies, the static meshes, and the visible triangles
  with the particles as points, one mesh for each material, the pad's joined by its resting meshes. The demo adds
  the thread as a curve. Each frame writes
  the bodies' poses and the particles. A mesh's colour chooses its material: the examples' pad and thread colours,
  black below 0.1, nickel otherwise.
- `render_example.py` runs an example with `ViewerOvrtx` in place of its OpenGL viewer, seen from the position and
  `look_at` target that the example sets; an example that aims by pitch and yaw needs `--eye` and `--target`.
- `render_recording.py` layers the materials over the recording's scene, poses its tools and cameras from its
  motion and renders a camera of it, whose principal point comes from its intrinsics. Its frames keep the source
  frame numbers of the recording's images.
- [materials.usda](src/isaaclab_suturebot/assets/materials.usda) holds the MDL materials. The pad is OmniSurface,
  the silicone of the recording's images: subsurface scattering of radius 1.0, 0.5 and 0.35 mm (red deepest) under
  a wet specular coat with the bumps of a normal map (`scripts/pad_normal_map.py`). The pad is drawn as one mesh,
  however the model or the recording splits it, so that its shading and scattering cross those seams; its texture
  coordinates are its positions from above, so its bumps move with the tissue. The wrists and jaws are OmniSurface
  nickel, a GGX conductor whose specular colour tints only the edges. The shafts are black OmniPBR without metal,
  up to their last 12 mm, which is nickel.
- [endoscope.usda](src/isaaclab_suturebot/assets/endoscope.usda) holds the light and the render product. A lamp
  just behind the lens lights the scene, brightest along the view and dimming towards its edges as the recording's
  images do, with a dim light that the cavity scatters back; what it does not light is black. A model's wider view
  has a lamp of wider spread, which shows its pad as bright as the recording's. The stage writers point the product
  at their camera, resolution and GPU.
- Frames are RTX's reference path tracing, 32 samples a frame and denoised: real-time path tracing draws the pad
  black where a reflection sees it, which blackens the needle and the jaws where they mirror the tissue. Each
  frame starts from no samples, as the scene moves; fewer leave the denoiser to smear the tissue's wet glints,
  which then flicker. No frame accumulates more, so the first is like the rest.

## Task design

**Control and actions**
- The policy acts at 15 Hz, as the paper's GR00T policies: one environment step is four 60 Hz frames of the
  suture solver.
- The actions are those of SutureBot's low-level policy (`action_mode: "hybrid"`, after
  [SRT](https://arxiv.org/abs/2407.12998)): the needle driver's next pose relative to its commanded pose, the
  change of position in the fixed frame of the environment and the change of orientation in the palm's own
  frame, and the jaw opening as it is. Seven values in [-1, 1]: up to 0.8 mm along each axis and 0.08 rad about
  each axis per step, shared equally by its four frames, and the jaw opening: closed up to 0.5, so that a policy
  that starts about 0 explores with the needle held, and fully open at 1. The jaw target follows by up to 0.02 rad
  a frame.
- As the dVRK takes each pose of SutureBot's policy with `servo_cp` and solves its inverse kinematics, the solver
  takes each frame's pose with its own (`take_tool_targets`). A pose beyond the tool's reach is not taken; the
  critic sees when that happens. The forceps is parked in the solver: the action is the needle driver's.

**Targets**
- Each episode draws its stitch: the scene's 10 mm stitch, shifted along the wound by up to 3 mm either way and
  shortened to as little as 8 mm, each by a random amount within the curriculum's spread. Every stitch of that
  range crosses both walls of the wound.
- The entry and exit are material points of the pad's surface, so they move with the tissue as the paper's point
  labels (insertion blue, exit green) mark points of it. The visualizers draw them in those colours.
- The spread begins at 0, where every stitch is the scene's, and grows by 0.1 each time 70% of a window of 64
  episodes succeed, to 1. Play draws from the full spread.

**Observations**
- The policy sees the palm pose and velocity, its commanded pose (what the action is relative to), the jaw angles
  and targets, the needle pose, velocity, tip and pose in the palm's frame, the target entry and exit as the
  tissue moves and each from the tip, whether the tip has entered, whether it is in tissue, the passages, the
  engaged track length and the previous action: 78 values, relative to the environment's origin. Orientations
  are the first two rows of the rotation matrix, as SutureBot's GR00T data holds them.
- The critic also sees the normal force of each jaw on the needle and whether the last target was out of reach.

**Rewards, success and the paper's measures**
- Dense shaping pays the decrease in the tip's distance to its target, per mm: the entry until the tip has
  entered, then the exit.
- The insertion error is the distance of the first entry from the target entry, and the exit error that of the
  exit that completes the stitch from the target exit, each taken at the end of the step in which it happened.
  Each pays `exp(-error / 2 mm)` once.
- Success means the tip has passed both walls of the wound with the needle in the jaws, the paper's criterion for
  this step (its "needle throw" sub-task): in at the entry and out into the wound, in at the far wall and out at the
  exit. The first entry must lie on the target entry's side of the wound and the last exit on the target exit's, so
  two shallow bites of one side do not count. It ends the episode. Dropping the needle (neither the jaws nor the
  tissue hold it for 0.25 s) or a stopped suture world ends it with a penalty; otherwise it ends after 15 s.
- Episodes start with the needle in the jaws over the scene's entry, the start of the solver's scene.

## Layout

```
src/isaaclab_suturebot/
  physics.py                                      Newton manager that steps the suture worlds with SolverSuture
  physics_cfg.py                                  its configuration, loadable before the runtime starts
  display.py                                      what the visualizers draw: whole pad, tools' CAD, thread, targets
  streaming.py                                    browser stream of rendered frames (ovstream WebRTC)
  render.py                                       USD stages of models and recordings, their OVRTX renderer
  assets/                                         MDL materials, the pad's normal map, the endoscope's light
  tasks/needle_insertion/config/dvrk/env_cfg.py   state task
  tasks/needle_insertion/config/dvrk/agents/      RSL-RL PPO config
  tasks/needle_insertion/mdp/                     actions, targets, observations, rewards, terminations, curriculum
scripts/render_demo.py                            the demo of the scripted procedure, path-traced or in OpenGL
scripts/render_example.py                         a solver example, path-traced
scripts/render_recording.py                       a dVRK recording's measured motion, path-traced
scripts/pad_normal_map.py                         writes the pad's normal map
docker/                                           image, launcher and its commands
nsys/                                             Nsight Systems profile of the task's steps, the many-world benchmark
docs/media/                                       the images and videos of this README
third_party/newton-solver-suturebot/              suture physics (submodule)
```
