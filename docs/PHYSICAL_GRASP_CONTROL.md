# Physical grasp control

New `suturebot-train`, `suturebot-scale`, and native `SutureEnvCfg` runs use
`physical_grasp`. The needle is an independent rigid body. The six Cartesian
controls set the gripper pose target for bounded inverse kinematics, and the
seventh changes its finite-force revolute jaw target. The worker commands six
physical joints: two shaft pivots around a fixed trocar, axial insertion, shaft
roll, and wrist pitch/yaw. The worker supplies the accepted needle, gripper, jaw, and thread
states. A visualization must not replace these with a fixed needle-to-tool
transform.

This control interface is distinct from the legacy `free_needle` task.
Checkpoints must match the control mode, physical configuration, and runtime.
Generate a current scaling gate before training and evaluate your own policies.

## Tools, fixed ports, and procedural control

PSM1 is the right-hand Large Needle Driver; PSM2 is the left-hand DeBakey forceps.
Their fixed port frames come from the registered `tissue3_215300` reference
recording and remain unchanged when IK fits a new target. The registration is
an estimated alignment to the phantom, not a measured robot-to-phantom
calibration. Each shaft can pivot, roll and slide axially through its own port.
The recorded reference shafts converge toward the working area; they are not
parallel, and their directions change with joint motion.

The viewer's procedural controller uses the Newton needle-insertion path between
the recording's original insertion and exit labels in `point_labels.json`.
The default physical-grasp configuration converts their registered world
positions into native phantom coordinates. The fixed ports and the stitch
therefore describe the same recorded workspace. The earlier generic `x=0`
stitch made the right needle driver reach across the parked left forceps.

Reset places the needle near its thread end in the LND bite, at 80% of its arc
length from the tip. For the source stitch, the tool is rotated −75° about the
needle tangent, then −15° about the resulting jaw-closing X axis. This oblique
bite leaves wrist travel for the insertion while retaining the fixed ports and
joint limits. These are explicit demonstration settings, not measured needle
grasp angles. Once contact settles, the controller follows the arc using the
measured needle-to-gripper transform and joint IK. The needle remains free to
slip. PSM2 holds its parked target throughout this demonstration.

Explicit `SutureSceneConfig(entry_xy=..., exit_xy=...)` selections remain
supported in native phantom metres. Other stitches retain the previous
transverse reset bite (−90° tangent rotation and zero oblique angle); their
reachability and clearance depend on the chosen targets. The source labels
apply by default to the bundled region 1 physical-grasp scene. The legacy
`free_needle` defaults and custom asset/region defaults remain unchanged.

The [SutureBot paper, Section 2.1](https://suturebot.github.io/static/SutureBot_NeurIPS_2025.pdf)
and [real procedure video](https://suturebot.github.io/) show a longer sequence:
left-forceps pickup and handoff to the right needle driver, followed by needle
insertion, release/regrasp and pull-through. The current controller implements
the insertion segment only; it does not replay those recordings or execute the
pickup, handoff, regrasp or knot-tying stages. No trained policy is required.

## Actions and physical state

All seven actions are clipped to `[-1,1]`:

| Index | Meaning |
| --- | --- |
| 0–2 | World-frame gripper target translation increment |
| 3–5 | World-frame gripper target rotation-vector increment |
| 6 | Increment in total jaw opening: negative closes, positive opens |

The source configuration binds the translation/rotation scales and
`jaw_step_rad` (currently 0.02 radians per control frame). The total opening is
clamped to the physical gripper's configured range. Each jaw has its own actual
joint position, velocity and actuator target. A zero action holds every target;
it does not open the jaws or overwrite a simulated body pose.

`needle_pose`/`needle_velocity` remain measured independent needle states.
`gripper_pose`, `gripper_velocity`, and `gripper_target_pose` distinguish accepted
motion from commands. In this mode `target_pose` is an explicit compatibility
alias for the gripper target, never a commanded needle pose. Additional fields
are `jaw_position_rad`, `jaw_velocity_rad_s`, `jaw_target_rad`,
`jaw_body_poses`, `jaw_body_velocities`, `jaw_contact_normal_force_n`,
`jaw_contact_count`, and `needle_relative_pose` (needle in the gripper frame).
`arm_joint_positions` and `arm_joint_targets` contain six coordinates per tool
in the order above; insertion is in metres and the other coordinates are radians.
`trocar_poses` remain fixed during a run. `rcm_diagnostics` reports shaft-axis
distance from each trocar and whether the trocar remains inside the shaft span.
An unreachable pose marks the scene failed; it never relocates the trocar.

Geometry specifies `rigid_body_labels`, `rigid_body_rest_poses`,
`needle_body_index`, `gripper_body_index`, and jaw body indices. Snapshots contain
`rigid_body_poses` and `rigid_body_velocities` in that same order. The Isaac Lab
mirror copies all bodies independently. Its kinematic free joints are state
mirrors only; the worker's actual MuJoCo joints and contacts determine motion.
The native Newton GL inspection mirror displays original tool and needle CAD
on their independent bodies with authored metallic materials. It displays the
active tissue, and does not add the physical thread to that inspection mirror.
The separate stereo renderer uses the actual tool/jaw/needle poses and worker
thread samples, including the full pad. Physical thread contact is compliant and discrete; it is not a
continuous collision/exclusion guarantee or a completed thread-through-eyelets
suturing model.

## Teacher and student observations

The new teacher/critic layout has 72 float32 values. Positions use metres before
the scaling below; quaternions use xyzw.

| Columns | Values |
| --- | --- |
| 0:3 | Needle position relative to entry, divided by 0.01 |
| 3:7 | Needle quaternion |
| 7:13 | Needle linear velocity divided by 0.01; angular velocity unchanged |
| 13:16 | Needle tip relative to entry, divided by 0.01 |
| 16:19 | Exit relative to entry, divided by 0.01 |
| 19:26 | Commanded gripper position relative to entry / 0.01, then quaternion |
| 26:30 | Accepted entry/exit and first/wrong-entry flags |
| 30:37 | Previous seven executed actions |
| 37:41 | Four-stage one-hot identifier |
| 41:44 | Tissue deformation / 0.01, interface force / 0.1, engagement / 0.01 |
| 44:51 | Actual gripper position relative to entry / 0.01, then quaternion |
| 51:57 | Actual gripper linear velocity / 0.01 and angular velocity |
| 57:59 | Actual two jaw angles |
| 59:61 | Actual two jaw angular velocities |
| 61:63 | Commanded two jaw angles |
| 63:65 | Measured two jaw–needle normal forces / 0.1 |
| 65:72 | Needle relative to gripper: translation / 0.01, then quaternion |

The optional teacher action-history mask zeros all seven columns 30:37 before
normalization. The default stereo student still sees only two consecutive
left/right RGB pairs (12 image channels), without any of these privileged
values. The explicit `stereo-command` variant adds 20 command values: gripper
target position / 0.1 and quaternion (7), previous actions (7), stage (4), and
jaw targets (2). It contains no measured needle, tissue, contact, or jaw state.

The existing approach/insertion/exit/extraction predicates retain their actual
needle/event/clearance checks. In physical-grasp mode, success additionally
requires positive integral contact counts for both jaws and each measured
jaw–needle normal force at least `grasp_contact_force_threshold_n` (default
1e-5 N). The reported forces come from the last accepted native integration
interval; body poses are its accepted endpoint. This is not a freshly recomputed
endpoint contact certificate. It does not certify frictional holding under load,
slip tolerance, or a sustained grip.

## Checkpoints, task IDs, and scaling

The new task IDs are `Isaac-SutureBot-Grasp-State-v0` and
`Isaac-SutureBot-Grasp-Stereo-v0`. The original `Isaac-SutureBot-State-v0` and
`Isaac-SutureBot-Stereo-v0` IDs remain explicitly legacy six-action tasks.
`--control-mode free_needle` selects that task explicitly in the main CLIs.

Checkpoint metadata records a versioned `control_contract`, including action
names, dimensions, observation layout and direct/contact-only needle actuation.
A checkpoint missing this metadata means legacy free-needle control. Omitted
CLI control mode restores its checkpoint's mode; an explicit incompatible mode
is rejected, including across teacher curriculum-stage transfers or student
weight initialization. Physical-grasp surgical images require appearance
`{"mode":"surgical","version":2}`; legacy surgical images remain version 1.
Minimal appearance remains version 1. These appearance versions cannot silently
substitute for one another when loading a student.

Physics-source hashes and complete physical configuration checks remain strict.
Adding grasp physics changes the solver hash even if a legacy branch remains.
Exact reproduction of an old selected checkpoint therefore requires its recorded
solver pin/runtime and scaling evidence; selecting `free_needle` alone does not
waive that check. Existing reference and BC collectors deliberately support only
legacy needle-target actions and reject physical-grasp input. Padding their
commands with a closed-jaw action would not supply a contact-aware expert.

Create a separate fresh gate rather than treating old eight-world evidence as
proof for the new dynamics:

```bash
.venv/bin/suturebot-scale --control-mode physical_grasp --num-envs 8 \
  --steps 120 --output outputs/scaling_grasp.json
.venv/bin/suturebot-train --control-mode physical_grasp --mode teacher \
  --stage approach --gate outputs/scaling_grasp.json --output logs/new_grasp_teacher
```

The gate checks concurrency, positive tissue volumes, fixed boundaries, finite
separate body/jaw/contact/thread state, actual jaw response, absence of solver
failure, and selective-reset isolation/restoration. It records the control
contract and binds programmatic collision geometry through solver source hashes
and physical configuration. This gate is a prerequisite for training, not an
insertion or grasp-load success certificate.
