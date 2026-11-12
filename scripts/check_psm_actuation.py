"""Check the bundled PSM joint drives using CPU rigid dynamics only.

This diagnostic does not attach the needle, simulate FEM tissue, perform
suturing or evaluate a learned policy. It imports the original articulated rig,
not the measured-motion recording scene used by ``fem_dvrk``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np


def asset_provenance(asset):
    from pxr import Sdf, UsdUtils

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(asset)))
    if unresolved:
        raise ValueError(f"Unresolved rig assets: {unresolved}")
    paths = {Path(layer.realPath).resolve() for layer in layers}
    paths.update(Path(path).resolve() for path in assets)
    manifest_path = asset.with_name("manifest.json")
    validation_path = asset.with_name("validation.json")
    paths.update((manifest_path, validation_path))
    manifest = json.loads(manifest_path.read_text())
    return {
        "asset": asset.name,
        "files_sha256": {
            os.path.relpath(path, asset.parent): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)
        },
        "manifest_recorded_asset_sha256": manifest["asset_sha256"],
        "manifest_asset_hash_matches": hashlib.sha256(asset.read_bytes()).hexdigest() == manifest["asset_sha256"],
        "assumptions": manifest["assumptions"],
        "source_urls": manifest["source_urls"],
    }


def check_actuation():
    # Set this before importing Warp/Newton. All models, arrays and kernels below
    # explicitly use CPU; no CUDA device or MPS daemon is needed.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import mujoco
    import newton
    import newton_solver_suturebot
    import warp as wp
    from newton.solvers import SolverMuJoCo

    asset = Path(newton_solver_suturebot.__file__).parent / "examples/assets/dvrk/suturebot_rig.usda"
    provenance = asset_provenance(asset)
    wp.init()
    builder = newton.ModelBuilder()
    builder.add_usd(
        str(asset),
        enable_self_collisions=True,
        collapse_fixed_joints=False,
        hide_collision_shapes=True,
        force_position_velocity_actuation=True,
    )
    model = builder.finalize(device="cpu")
    # Isolate actuation from gravity compensation. These illustrative gains and
    # inertias have not been calibrated for a physical dVRK.
    model.set_gravity((0.0, 0.0, 0.0))
    solver = SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        iterations=30,
        ls_iterations=10,
        integrator="implicitfast",
        kinematic_switchable_roots=False,
    )
    state, next_state = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    control = model.control()
    labels = list(model.joint_label)
    body_labels = list(model.body_label)
    q_starts = model.joint_q_start.numpy()
    dof_starts = model.joint_qd_start.numpy()
    target_starts = model.joint_target_q_start.numpy()
    joint_types = model.joint_type.numpy()
    stiffness, damping = model.joint_target_ke.numpy(), model.joint_target_kd.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    effort_limits = model.joint_effort_limit.numpy()
    targets = control.joint_target_q.numpy()
    initial = state.joint_q.numpy()
    commands = []
    for tool, target in (("PSM1", 0.02), ("PSM2", -0.02)):
        joint_label = f"/SutureBot/{tool}/Joints/rcm_yaw"
        joint = labels.index(joint_label)
        dof, coordinate = int(dof_starts[joint]), int(q_starts[joint])
        if not lower[dof] < target < upper[dof]:
            raise ValueError(f"Diagnostic target exceeds {joint_label}'s limits")
        targets[int(target_starts[joint])] = target
        commands.append(
            {
                "joint": joint_label,
                "coordinate": coordinate,
                "target_rad": target,
                "initial_rad": float(initial[coordinate]),
            }
        )
    control.joint_target_q.assign(targets)
    pose = state.body_q.numpy()
    insertion_bodies = [body_labels.index(f"/SutureBot/{tool}/insertion") for tool in ("PSM1", "PSM2")]
    pivots = np.array([pose[body_labels.index(f"/SutureBot/{tool}/yaw"), :3] for tool in ("PSM1", "PSM2")])
    dt, steps = 1 / 240, 120
    all_finite, maximum_rcm_error, maximum_effort, maximum_effort_excess = True, 0.0, 0.0, 0.0
    native = solver.mj_model
    for step in range(steps):
        state.clear_forces()
        solver.step(state, next_state, control, None, dt)
        state, next_state = next_state, state
        q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
        poses, twists = state.body_q.numpy(), state.body_qd.numpy()
        efforts = solver.mj_data.qfrc_actuator
        all_finite &= all(np.isfinite(values).all() for values in (q, qd, poses, twists, efforts))
        if not all_finite:
            break
        maximum_effort = max(maximum_effort, float(np.abs(efforts).max()))
        for joint in range(native.njnt):
            if native.jnt_actfrclimited[joint]:
                value = efforts[native.jnt_dofadr[joint]]
                minimum, maximum = native.jnt_actfrcrange[joint]
                maximum_effort_excess = max(maximum_effort_excess, float(minimum - value), float(value - maximum))
        for body, pivot in zip(insertion_bodies, pivots, strict=True):
            axis = np.asarray(wp.quat_rotate(wp.quat(*poses[body, 3:]), wp.vec3(0, 0, 1)))
            maximum_rcm_error = max(maximum_rcm_error, float(np.linalg.norm(np.cross(pivot - poses[body, :3], axis))))
        for command in commands:
            actual = float(q[command["coordinate"]])
            if step == 0:
                command["first_step_rad"] = actual
            command["final_rad"] = actual
    for command in commands:
        target_delta = command["target_rad"] - command["initial_rad"]
        first_delta = command.get("first_step_rad", command["initial_rad"]) - command["initial_rad"]
        actual_delta = command.get("final_rad", command["initial_rad"]) - command["initial_rad"]
        command.update(
            actual_delta_rad=actual_delta,
            initial_error_rad=abs(target_delta),
            final_error_rad=abs(target_delta - actual_delta),
            first_step_is_finite_dynamic_response=bool(0 < first_delta / target_delta < 0.9),
            settled_near_target=bool(abs(target_delta - actual_delta) < abs(target_delta) * 0.02),
        )
    joints = []
    for index, label in enumerate(labels):
        if "/PSM" not in label:
            continue
        dof = int(dof_starts[index])
        joints.append(
            {
                "label": label,
                "type": newton.JointType(int(joint_types[index])).name,
                "stiffness": float(stiffness[dof]),
                "damping": float(damping[dof]),
                "effort_limit": float(effort_limits[dof]),
                "limits": [float(lower[dof]), float(upper[dof])],
            }
        )
    masses, inertias = model.body_mass.numpy(), model.body_inertia.numpy()
    checks = {
        "two_complete_instrument_chains": len(joints) == 16
        and all(sum(f"/{tool}/" in joint["label"] for joint in joints) == 8 for tool in ("PSM1", "PSM2")),
        "positive_masses_and_inertias": bool(np.all(masses > 0) and np.all(np.linalg.eigvalsh(inertias) > 0)),
        "all_instrument_coordinates_driven": all(joint["stiffness"] > 0 and joint["damping"] > 0 for joint in joints),
        "all_instrument_efforts_limited": int(np.count_nonzero(native.jnt_actfrclimited)) == 16
        and all(np.isfinite(joint["effort_limit"]) and joint["effort_limit"] > 0 for joint in joints),
        "all_states_and_efforts_finite": bool(all_finite),
        "effort_limits_respected": maximum_effort_excess <= 1e-6,
        "rcm_constraints_preserved": maximum_rcm_error < 1e-6,
        "both_commands_move_through_dynamics": all(
            command["first_step_is_finite_dynamic_response"] for command in commands
        ),
        "both_commands_reach_target_tolerance": all(command["settled_near_target"] for command in commands),
    }
    return {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "scope": "CPU rigid PSM joint-actuation diagnostic; no needle grasp, tissue, suturing or learned policy",
        "device": "cpu",
        "learned_policy": False,
        "integrated_suturing": False,
        "needle_attached": False,
        "provenance": provenance,
        "provenance_warnings": []
        if provenance["manifest_asset_hash_matches"]
        else [
            "The historical manifest asset digest differs from the current packaged USD. "
            "The files_sha256 entries identify the bytes actually imported; this diagnostic "
            "does not certify the historical manifest digest."
        ],
        "diagnostic_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("newton", "warp-lang", "mujoco", "newton-solver-suturebot")},
        "configuration": {
            "gravity_m_s2": [0, 0, 0],
            "timestep_s": dt,
            "steps": steps,
            "duration_s": dt * steps,
            "integrator": "implicitfast",
            "contacts_enabled": not bool(native.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT),
        },
        "model": {
            "body_count": model.body_count,
            "joint_count": model.joint_count,
            "joint_coord_count": model.joint_coord_count,
            "joint_dof_count": model.joint_dof_count,
            "body_labels": body_labels,
            "body_mass_kg": masses.tolist(),
            "minimum_inertia_eigenvalue_kg_m2": float(np.linalg.eigvalsh(inertias).min()),
            "instrument_joints": joints,
            "native_body_count": native.nbody,
            "native_joint_count": native.njnt,
            "native_nq": native.nq,
            "native_nv": native.nv,
            "native_nu": native.nu,
            "native_joint_actuator_force_limits": native.jnt_actfrcrange.tolist(),
        },
        "commands": commands,
        "maximum_rcm_error_m": maximum_rcm_error,
        "maximum_generalized_actuator_effort": maximum_effort,
        "maximum_actuator_effort_limit_excess": maximum_effort_excess,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/psm_actuation.json"))
    args = parser.parse_args(argv)
    report = check_actuation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"all_passed": report["all_passed"], "output": str(args.output), "scope": report["scope"]}))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
