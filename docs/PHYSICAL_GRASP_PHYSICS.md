# Physical distal grasp and thread

The current default integration uses `physical_grasp`: a separate MuJoCo
needle is held by contact between independently actuated jaws. The worker
advances the needle, both distal tools, regional FEM tissue and an ANCF thread.
The stereo renderer reads their accepted states. The legacy `free_needle` task remains a separate control mode.

## What moves the needle

Each tool has a fixed remote center of motion (RCM), representing its trocar.
Two revolute joints pivot the shaft about that point. An axial slide inserts
or retracts the shaft, followed by shaft roll, two wrist joints and two
independently actuated jaws. Native MuJoCo position actuators have finite gains
and effort limits. The second tool holds a parked target with an open bite.
The needle has its own free joint and gravity, with loads from jaw contact,
tissue and the thread. There is no weld or equality constraint between tool and
needle and no direct needle pose servo in this mode. Opening the jaws or
applying enough external load can release or slip the needle.

The fixed ports use the registered `tissue3_215300` recording geometry in
[`recording.json`](../third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/assets/dvrk/recordings/tissue3_215300/recording.json).
Their separation is approximately 172 mm; the reference shafts converge by
about 44° toward the workspace. These are values from an estimated recording
registration, not independently measured robot-to-phantom calibration, and the
shaft angle changes as the joints move. The source dataset contains different
RCM and phantom placements, so this reference is one layout rather than a
universal SutureBot calibration.

The initial shaft directions use registered frame 4 roll-body transforms.
PSM1's roll reference is shifted by π about its own shaft axis so the insertion
fits the surrogate's roll range; the source port position and shaft direction
are unchanged. PSM2 is parked near the recorded pose with wrist pitch set to
−1.0 rad, because the recorded wrist pitch exceeds the surrogate's limit.
Neither arm replays recorded motion.

Reset places the needle in the right tool's jaw bite and solves the initial
joint coordinates against those fixed ports. The nominal trocar-to-roll-origin
distance is 180 mm; insertion can vary by ±50 mm. Shaft yaw/pitch are limited
to ±0.6 rad, roll to ±π, and wrist pitch/yaw to ±1.1 rad. The world attachments
stay fixed throughout a run; the joint chains enforce the RCM mechanically.
Viewer trocar markers show those points but add no collision or constraint.

Bounded inverse kinematics fits the commanded wrist pose on a separate native
MuJoCo scratch state. Its six joint coordinates become actuator targets; no
IK pose or coordinate is copied into the running simulation. Unreachable
commands fail instead of moving the trocar. This is a reduced articulated
PSM surrogate, without full arm hardware, transmissions, tool exchanges,
camera-driven pickup or handoff.

PSM1/right is the Large Needle Driver and PSM2/left is the DeBakey forceps,
matching the [SutureBot hardware setup](https://suturebot.github.io/static/SutureBot_NeurIPS_2025.pdf).
The LND visual preserves source 420006 CAD. The DeBakey visual is photo-estimated,
not manufacturer CAD; its provenance is explicit in
[`tool_geometry.json`](../third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/assets/dvrk/recordings/tissue3_215300/tool_geometry.json).
Both physical tools currently use the same simplified jaw capsule dimensions,
so their different visual shapes do not establish instrument-specific contact
or force calibration.

The physical geometry uses the bundled PSM jaw hinge frames and capsule
proxies. Local +Y runs along the jaws, X is the closing direction and Z is the
hinge axis. The original capsule proxy gap at zero angle is 0.20 mm; the
needle diameter is 0.56 mm, so contact stops closure before the zero target.
The CAD's section at the 6 mm bite has an approximately 0.065 mm gap. Capsules
approximate those faces without resolving teeth or serrations. Shaft and wrist
capsules use a 240 mm shaft centreline (`GrasperConfig.shaft_length_m`, down from
the source 547 mm) and the original wrist dimensions. The CAD's proximal tube
end moves by the same length difference; its diameter, distal detail and jaws
are preserved. The native MuJoCo and thread-contact capsules use the same
shortened endpoints attached to their actual shaft, wrist and jaw bodies.
The shaft length covers the fixed port throughout the allowed insertion
range; incompatible shorter lengths are rejected. Link masses and inertias
remain explicit demonstration parameters rather than values recomputed from
the shortened CAD. Tool-link weight is assumed
gravity compensated; the independent needle still receives its full weight.
Tool friction, gains and contact parameters are demonstration values, not measured
dVRK identification. Source CAD appearance also does not establish calibrated
optical properties.

The wrist capsule overlaps its own two jaw capsules at the articulation.
These two proxy pairs per tool are excluded from native self-contact to avoid
spurious internal forces. Needle, thread, shaft, opposing-jaw and inter-tool
contact handling remains enabled.

The FEM coupling acts on the needle and thread. Jaw/shaft capsules interact
with the needle and other eligible native rigid bodies, and with the physical
thread. There is no direct grasper–FEM contact solver or full-arm collision
model. Tools can therefore overlap tissue without receiving tool/tissue
reaction forces; the original CAD appearance does not imply those missing
interactions.

## Thread and reaction forces

The worker owns the thread state. Its defaults are:

| Quantity | Value |
| --- | --- |
| Length and elements | 180 mm, 90 cubic ANCF elements |
| Radius | 0.15 mm |
| Young's modulus and density | 2 MPa, 1140 kg/m³ |
| Gravity and mass damping | 9.81 m/s², 2 s⁻¹ |
| Maximum Newton updates per accepted interval | 2 |
| Normal contact stiffness | Tissue modulus × mean sampled tetrahedral edge length |
| Contact smoothing | 10% of thread radius |
| Surface and tool friction coefficient | 0.2 by default |

The thread tail is free; its head attaches to the actual needle tail through
the source `ThreadAttachment` solve. The attachment uses the real needle's
mass and inertia, with no assumed support from the former needle servo. Its
compliant head may differ from the needle tail while reaction forces converge;
`head_to_needle_tail_error_m` reports that discrepancy. Initial loose rows are
not pre-settled or certified collision-free.

`ThreadTissueCoupling` supplies contact with the full phantom surface and
returns reactions to active FEM nodes. `ThreadRigidCapsuleContact` uses the
same body IDs, endpoints and radii as the actual needle, shaft, wrist and jaw
collision capsules. It keeps simultaneous contacts for different bodies,
including both opposing jaws. Only the attached first two elements are
excluded from needle contact; that does not exclude contact with a tool.

Each contact uses the thread element's chord to select a nearby capsule and a
material coordinate. The subsequent ANCF solve evaluates forces on the cubic
centreline at that coordinate. Normal contact and the lagged Coulomb friction
potential enter the solver's gradient, positive tangent approximation and line
search. Friction anchors move with actual body poses. No renderer projection
or hidden position overwrite separates colliding objects.

Fresh thread forces have equal and opposite rigid force and torque at the
same ANCF application points. Stored reactions are relaxed and applied one
accepted interval later. The tissue uses the source relaxation law; rigid
contact relaxation accounts for body mass, minimum inertia and active contact
count. This means fresh opposing loads balance, while asynchronously applied
relaxed loads need not balance instantaneously. Every rejected rigid/FEM trial
leaves thread and friction history unchanged. Sampling `thread_positions` for
a camera advances no physics.

## Control and model compatibility

The physical task uses seven actions: six world-frame wrist-target increments,
converted through bounded IK, and one jaw-opening increment. Its teacher state has 72 values;
the default student receives only stereo RGB history. These are different
contracts from the legacy six-action, 43-state directly driven needle task.
Checkpoint/control metadata must match the selected task.

Start with one procedural viewer scene to inspect motion and contact without
training. After validating that scene, run the physical eight-scene checks from
the repository root:

```bash
scripts/with_mps.py .venv/bin/python -m isaaclab_suturebot.scaling \
  --control-mode physical_grasp --output outputs/new_physical_scaling.json
scripts/with_mps.py .venv/bin/python scripts/render_stereo.py \
  --control-mode physical_grasp --num-envs 8 --steps 12 \
  --width 192 --height 144 --output outputs/new_physical_stereo
```

A successful gate is tied to the physical configuration and source identity.
Changing to this articulated `physical_grasp` model requires its own gate;
earlier free-needle or free-palm reports do not cover its bodies and joints. The source
`SutureSceneConfig` itself retains `free_needle` as its default for existing
example compatibility. This project's integration and commands above select
`physical_grasp` explicitly or by their new default.

## Model limits

The bilateral-grasp success guard requires positive native jaw contacts in the
last solved interval. Contact forces describe that interval's input geometry;
accepted endpoint poses are reported separately. This is not an endpoint
contact certificate or a settled-grasp dwell condition.

Contact is compliant and discrete. One contact is retained per element and
body/radius group, the Coulomb bound is lagged, and the thread iteration cap
does not guarantee convergence. Thread self-contact uses the source
frictionless chord approximation; torsion is not resolved.

There are no material eyelets or puncture-track constraints for the thread.
Pickup, handoff, thread pull-through, wound closure, and knot tying need further
implementation. The articulated surrogate does not model the complete dVRK
arm hardware or its calibrated actuator dynamics.

Run the eight-scene gate for your checkout before training, then evaluate your
own checkpoints. See [parallel simulation](PERFORMANCE.md) for the commands and
the source [physical contact method](../third_party/newton-solver-suturebot/docs/method.md#physical-distal-grasp-and-worker-owned-thread)
for equations and implementation details.
