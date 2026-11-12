# Available PSM articulations

The bundled original `suturebot_rig.usda` contains two physically articulated
instrument chains. They are available assets, separate from the held-needle
FEM backend used for training in this repository. The `fem_dvrk` recording
example instead loads prepared measured-motion replay scenes. Its imported
14 bodies and zero joints do not describe the original articulated rig.

Run the CPU diagnostic from the repository root:

```bash
uv run --locked --extra isaaclab python scripts/check_psm_actuation.py \
  --output outputs/psm_actuation.json
```

No GPU, MPS daemon, scaling gate or dataset checkout is required. The script
imports the bundled USD into Newton and native CPU MuJoCo, applies opposite
0.02-rad yaw targets to PSM1 and PSM2, and advances 120 physical steps at
1/240 s. Gravity is zero for this actuation check. Joint commands change drive
targets; FK initializes the state once, and MuJoCo advances all subsequent
states. The needle remains a separate free body. There is no tissue, needle
grasp, suturing task or learned policy in this diagnostic.

The [recorded result](validation/psm_actuation.json) verifies:

| Property | Result |
| --- | --- |
| Newton rigid bodies / joints | 18 / 18 |
| Instrument coordinates | 16: eight per instrument |
| Native MuJoCo position / velocity coordinates | 23 / 22 |
| Native position and velocity actuators | 32 |
| PSM1 yaw after first step / after 0.5 s | 0.000422 / 0.019973 rad |
| PSM2 yaw after first step / after 0.5 s | -0.000445 / -0.019972 rad |
| Maximum RCM axis error | 9.50 nm |
| Actuator effort limit excess | 0 |

Each instrument has RCM yaw and pitch, insertion, roll, wrist pitch and yaw,
and two jaw hinges. The imported limits bound hinge actuator efforts to
2 N m and insertion to 30 N. All masses and inertia eigenvalues are positive,
and every sampled rigid state and actuator effort was finite. This small
zero-gravity motion check does not validate large workspace moves, contacts,
gravity compensation or hardware accuracy.

The report hashes the USD, its referenced geometry layer, manifest and original
validation metadata, and records dependency versions. The historical manifest's
stored USD digest differs from the current packaged USD; the report retains
both identities and flags this mismatch explicitly. Its `files_sha256` entries
identify the files actually imported, rather than asserting that the historical
digest verifies them. No source asset is rewritten by the diagnostic.

The source asset's manifest explicitly identifies masses, inertias, drive gains,
friction and collision proxies as demonstration parameters. The RCM registration
is fitted to an approximate fixture arrangement; PSM2 uses an LND-based DeBakey
surrogate. These are not calibrated dVRK hardware dynamics. See the submodule's
`src/newton_solver_suturebot/examples/assets/dvrk/README.md`, `manifest.json`
and third-party notices.

## Integrating an articulated suturing task

1. Import a PSM chain and the unchanged needle geometry with a physical fixed
   grasp joint. Preserve the needle's separate body index so the insertion
   forces act on it and joint reactions transfer those forces to the tool.
   The current original rig leaves the needle free; no grasp is implicit.
2. Replace the free-needle Cartesian wrench servo with finite joint drives.
   `NeedleDrive.configure_mujoco()` requires a world FREE joint, and
   `example_fem_needle_insertion.py` currently assumes one rigid body during
   construction and reset. A dedicated articulated scene adapter must restore
   joint states, drive targets and MuJoCo integration state consistently.
3. Solve joint-limited six-dimensional IK for the needle pose and an explicit
   grasp transform. The existing `_suturebot_press.py` solves only three
   position coordinates with neutral wrists. Check the entire insertion and
   extraction path against joint limits, RCM constraints and collisions;
   the roughly 3.66-rad full extraction rotation may require a different grasp
   or regrasp. Scratch-state IK can generate drive targets, but must not
   overwrite the simulated robot poses.
4. Use and validate the general MuJoCo path in `NeedleTissueCoupler`. It accepts
   a needle body index and joint controls, but the compact free-body bridge,
   shaft preconditioner and captured coupled trials support only the existing
   single free needle. An articulated model therefore needs new convergence,
   reaction-force and rejected-step restoration checks, plus a new measured
   eight-scene scaling gate. Existing held-needle timings do not transfer.
5. Certify jaws and shaft stay clear of the full tissue pad, or integrate their
   contact forces consistently with the nonlinear tissue solve. Needle
   puncture coupling alone does not provide tool-to-tissue contact. The legacy
   `_suturebot_contact_demo.py` demonstrates physical joint actuation and
   surface contact, but has no needle puncture or thread mechanics.
6. Expose joint positions, velocities, targets and limits to the new task;
   update physical reset, action scaling and stereo geometry. Evaluate actual
   entry, exit and whole-shaft clearance before training the new action space.

The current held-needle task and its checkpoints remain useful for the existing
primitive. This CPU diagnostic does not make them articulated robot policies.

A subsequent [offline six-dimensional IK check](PSM_TRACE_IK.md) used the actual
successful BC needle trace. Three of 36 fixed grasp choices reached every one of
its 227 recorded entry/exit poses within the original PSM1 limits. The complete
grid, grasp assumptions, joint margins and numerical trajectories are archived.
Those three choices place their grasp center inside the undeformed pad for 55
samples, reaching 1.357 mm depth. This narrows the next grasp/clearance experiment;
it does not establish a physically usable grasp, dynamic tracking, tool-to-tissue
clearance or full extraction.
