"""CPU-only PSM1 pose IK of an accepted simulated needle trace; no coupled physics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

JOINTS = ("rcm_yaw", "rcm_pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw")


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-8:
        raise ValueError("A finite xyz/xyzw pose is required")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def assumed_grasp(centerline, normal, *, fraction, grip_distance, roll_degrees):
    """Place a selected needle shaft point at a local +Y jaw bite point.

    The local shaft tangent maps to tool +Z (the jaw hinge axis), transverse
    to the +Y jaw length and +X closing direction. A constant rotation about
    that tangent chooses the needle plane. This is a frame assumption, not
    a claim that the authored collision shapes achieve a stable grasp.
    """
    points = np.asarray(centerline, dtype=float)
    normal = np.asarray(normal, dtype=float)
    if not 0 < fraction < 1 or not np.isfinite([fraction, grip_distance, roll_degrees]).all() or grip_distance <= 0:
        raise ValueError("Grasp fraction must be inside (0,1), with finite positive grip distance")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("A finite ordered needle centerline is required")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(lengths <= 0) or normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-8:
        raise ValueError("Grasp needs nondegenerate centerline segments and normal")
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    distance = fraction * cumulative[-1]
    index = min(int(np.searchsorted(cumulative, distance, side="right") - 1), len(lengths) - 1)
    point = points[index] + (distance - cumulative[index]) / lengths[index] * (points[index + 1] - points[index])
    tangent = (points[index + 1] - points[index]) / lengths[index]
    normal = normal - tangent * np.dot(normal, tangent)
    if np.linalg.norm(normal) < 1e-8:
        raise ValueError("Needle normal cannot be parallel to its tangent")
    normal /= np.linalg.norm(normal)
    needle_basis = np.column_stack((tangent, normal, np.cross(tangent, normal)))
    tool_basis = np.column_stack(([0, 0, 1], [0, 1, 0], [-1, 0, 0]))
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec([0, 0, np.deg2rad(roll_degrees)]).as_matrix() @ tool_basis @ needle_basis.T
    result[:3, 3] = np.array([0, grip_distance, 0]) - result[:3, :3] @ point
    return result, point, tangent


def solve_pose(fk, target, guess, lower, upper, *, rotation_length=0.01):
    """Bounded six-coordinate position AND orientation fit on scratch kinematics."""

    def residual(values):
        actual = fk(values)
        rotation = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()
        return np.r_[actual[:3, 3] - target[:3, 3], rotation * rotation_length]

    solution = least_squares(
        residual,
        np.clip(guess, lower, upper),
        bounds=(lower, upper),
        x_scale=[1, 1, 0.1, 1, 1, 1],
        diff_step=1e-5,
        max_nfev=180,
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
    )
    error = residual(solution.x)
    return (
        solution.x,
        float(np.linalg.norm(error[:3])),
        float(np.linalg.norm(error[3:]) / rotation_length),
        solution.nfev,
    )


def load_successful_trace(path, world):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        mask = archive["first_episode_mask"]
        if mask.ndim != 2 or mask.dtype != np.bool_ or not 0 <= world < mask.shape[1]:
            raise ValueError("Trace needs a valid world and boolean first-episode mask")
        selected = mask[:, world]
        steps = np.flatnonzero(selected)
        if not len(steps) or not np.array_equal(steps, np.arange(len(steps))):
            raise ValueError("First-episode samples must form an uninterrupted prefix starting at zero")
        poses = archive["needle_pose"][selected, world].copy()
        tips = archive["tip_position"][selected, world].copy()
        times = archive["physical_time_s"][selected, world].copy()
    if poses.shape != (len(steps), 7) or tips.shape != (len(steps), 3) or times.shape != (len(steps),):
        raise ValueError("Malformed trace pose/tip/time dimensions")
    if not all(np.isfinite(value).all() for value in (poses, tips, times)) or np.any(np.diff(times) <= 0):
        raise ValueError("First-episode poses must be finite with increasing physical timestamps")
    episode = metadata["evaluation"]["episodes"][world]
    if episode is None or episode.get("success") is not True or episode.get("failure") or episode.get("timeout"):
        raise ValueError("Choose a trace world with an actual successful first episode")
    if episode["steps"] != len(steps):
        raise ValueError("Trace does not include every pre-action sample through its terminal transition")
    return metadata, poses, tips, times, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/psm_trace_ik.json"))
    parser.add_argument("--world", type=int, default=0)
    parser.add_argument(
        "--grasp-fraction", type=float, default=0.75, help="Fraction along authored collision centerline, tip to tail"
    )
    parser.add_argument(
        "--grip-distance", type=float, default=0.006, help="Assumed jaw bite distance from wrist-yaw pin, metres"
    )
    parser.add_argument("--grasp-roll-degrees", type=float, default=0)
    parser.add_argument("--position-tolerance", type=float, default=0.0001)
    parser.add_argument("--orientation-tolerance", type=float, default=0.01)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.resolve() == args.trace.resolve():
        parser.error("Output must be a separate .json file")
    if (
        not np.isfinite([args.position_tolerance, args.orientation_tolerance]).all()
        or min(args.position_tolerance, args.orientation_tolerance) <= 0
    ):
        parser.error("IK residual tolerances must be positive and finite")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import mujoco
    import newton
    import newton_solver_suturebot
    import warp as wp
    from check_psm_actuation import asset_provenance
    from newton.solvers import SolverMuJoCo
    from newton_solver_suturebot import NeedleGeometry

    metadata, poses, tips, times, steps = load_successful_trace(args.trace, args.world)
    evaluation = metadata["evaluation"]
    episode = evaluation["episodes"][args.world]
    asset = Path(newton_solver_suturebot.__file__).parent / "examples/assets/dvrk/suturebot_rig.usda"
    manifest = json.loads(asset.with_name("manifest.json").read_text())
    if not np.allclose(manifest["source_to_simulation_transform"], np.eye(4)):
        raise ValueError("Unexpected rig registration; no automatic coordinate fitting is performed")
    geometry = NeedleGeometry.load()
    needle_sha = hashlib.sha256(geometry.asset_path.read_bytes()).hexdigest()
    if evaluation["runtime_identity"]["assets"]["files"].get("needle/needle.usda") != needle_sha:
        raise ValueError("Current needle asset differs from the recorded physical trace")
    local_tips = Rotation.from_quat(poses[:, 3:]).inv().apply(tips - poses[:, :3])
    tip_frame_error = float(np.linalg.norm(local_tips - geometry.tip, axis=1).max())
    if tip_frame_error > 1e-6:
        raise ValueError("Trace needle body coordinates do not match the imported needle geometry")
    if args.grip_distance >= manifest["arms"]["PSM1"]["tip_local_m"][1]:
        parser.error("Assumed bite point must lie before the manifest's jaw tip")
    tool_from_needle, point, tangent = assumed_grasp(
        geometry.centerline,
        geometry.arc_normal,
        fraction=args.grasp_fraction,
        grip_distance=args.grip_distance,
        roll_degrees=args.grasp_roll_degrees,
    )
    wp.init()
    builder = newton.ModelBuilder()
    builder.add_usd(
        str(asset), collapse_fixed_joints=False, hide_collision_shapes=True, force_position_velocity_actuation=True
    )
    model = builder.finalize(device="cpu")
    solver = SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)
    native, scratch = solver.mj_model, solver.mj_data
    ids = np.array(
        [mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_JOINT, f"_SutureBot_PSM1_Joints_{name}") for name in JOINTS]
    )
    body = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_BODY, "_SutureBot_PSM1_wrist_yaw")
    shaft = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_BODY, "_SutureBot_PSM1_insertion")
    if min(*ids, body, shaft) < 0 or not np.all(native.jnt_limited[ids]):
        raise ValueError("The rig must expose all six bounded PSM1 coordinates and wrist/shaft bodies")
    coordinates = native.jnt_qposadr[ids]
    base = scratch.qpos.copy()
    lower, upper = native.jnt_range[ids].T

    def fk(values):
        scratch.qpos[:] = base
        scratch.qpos[coordinates] = values
        mujoco.mj_kinematics(native, scratch)
        matrix = np.eye(4)
        matrix[:3, 3] = scratch.xpos[body]
        matrix[:3, :3] = scratch.xmat[body].reshape(3, 3)
        return matrix

    targets = np.stack([pose_matrix(pose) @ np.linalg.inv(tool_from_needle) for pose in poses])
    # Deterministic initial roll seeds, then warm-start every following frame.
    candidates = []
    for roll in (0, -2.5, 2.5):
        seed = base[coordinates].copy()
        seed[3] = roll
        candidates.append(solve_pose(fk, targets[0], seed, lower, upper))
    guess = min(candidates, key=lambda item: item[1] ** 2 + (0.01 * item[2]) ** 2)[0]
    solutions, position_errors, orientation_errors, evaluations, rcm_errors = [], [], [], [], []
    actual_tool = []
    pivot = np.asarray(manifest["arms"]["PSM1"]["pivot_m"])
    for target in targets:
        guess, position_error, orientation_error, calls = solve_pose(fk, target, guess, lower, upper)
        actual_tool.append(fk(guess))
        shaft_axis = scratch.xmat[shaft].reshape(3, 3)[:, 2]
        rcm_errors.append(float(np.linalg.norm(np.cross(pivot - scratch.xpos[shaft], shaft_axis))))
        solutions.append(guess.copy())
        position_errors.append(position_error)
        orientation_errors.append(orientation_error)
        evaluations.append(calls)
    solutions = np.asarray(solutions)
    within = (np.asarray(position_errors) <= args.position_tolerance) & (
        np.asarray(orientation_errors) <= args.orientation_tolerance
    )
    delta = np.diff(solutions, axis=0)
    dt = np.diff(times)
    if len(dt) and np.any(dt <= 0):
        raise ValueError("First-episode physical timestamps must increase")
    report = {
        "schema_version": 1,
        "scope": "Offline six-dimensional PSM1 IK of accepted simulated needle poses; NOT articulated dynamics, coupled suturing, a validated grasp, or measured dVRK motion",
        "trace": str(args.trace.resolve()),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "source_checkpoint_sha256": metadata["checkpoint_sha256"],
        "source_stage": evaluation["stage"],
        "source_episode": episode,
        "world": args.world,
        "frames": len(poses),
        "trace_convention": "Only first-episode pre-action poses; final terminal physical pose is absent",
        "rig": asset_provenance(asset),
        "needle_asset_sha256": needle_sha,
        "maximum_source_tip_body_frame_error_m": tip_frame_error,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "coordinate_assumption": "Unchanged phantom-native world frame; no fitted registration or trajectory deformation",
        "grasp_assumption": {
            "tool_body": "/SutureBot/PSM1/wrist_yaw",
            "fraction_tip_to_tail": args.grasp_fraction,
            "point_needle_local_m": point.tolist(),
            "tangent_needle_local": tangent.tolist(),
            "jaw_bite_point_tool_local_m": [0, args.grip_distance, 0],
            "roll_about_tool_z_degrees": args.grasp_roll_degrees,
            "tool_from_needle": tool_from_needle.tolist(),
            "meaning": "Needle tangent along tool +Z, transverse to +Y jaw length and +X closing direction; fixed plane roll. Jaws remain at authored coordinates; no contact-stability claim.",
        },
        "solver": "scipy bounded least_squares on native CPU MuJoCo scratch FK, six coordinates; three initial roll seeds then previous solution",
        "physics_steps": 0,
        "native_time_after_scratch_fk_s": float(scratch.time),
        "unselected_coordinates_unchanged": bool(
            np.array_equal(np.delete(scratch.qpos, coordinates), np.delete(base, coordinates))
        ),
        "collision_checked": False,
        "tissue_deformation_replayed": False,
        "joint_names": list(JOINTS),
        "joint_units": ["rad", "rad", "m", "rad", "rad", "rad"],
        "limits": np.column_stack((lower, upper)).tolist(),
        "position_tolerance_m": args.position_tolerance,
        "orientation_tolerance_rad": args.orientation_tolerance,
        "frames_within_ik_tolerances": int(within.sum()),
        "all_frames_within_ik_tolerances": bool(within.all()),
        "maximum_position_error_m": max(position_errors),
        "maximum_orientation_error_rad": max(orientation_errors),
        "maximum_rcm_axis_error_m": max(rcm_errors),
        "minimum_limit_margin_per_joint": np.minimum(solutions - lower, upper - solutions).min(axis=0).tolist(),
        "maximum_coordinate_increment_per_joint": np.abs(delta).max(axis=0).tolist() if len(delta) else [0.0] * 6,
        "maximum_coordinate_rate_per_joint": (np.abs(delta) / dt[:, None]).max(axis=0).tolist()
        if len(delta)
        else [0.0] * 6,
        "continuity_scope": "Finite differences at recorded times, not validation of actuator velocity/acceleration limits",
        "failed_control_steps": steps[~within].tolist(),
        "position_errors_m": position_errors,
        "orientation_errors_rad": orientation_errors,
        "optimizer_evaluations_per_frame": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    archive = args.output.with_suffix(".npz")
    if archive.resolve() == args.trace.resolve():
        raise ValueError("Output archive must not replace the input trace")
    np.savez_compressed(
        archive,
        control_steps=steps,
        physical_time_s=times,
        needle_poses=poses,
        desired_tool_poses=targets,
        actual_tool_poses=np.asarray(actual_tool),
        joint_coordinates=solutions,
        within_ik_tolerances=within,
        metadata_json=np.asarray(json.dumps(report, allow_nan=False)),
    )
    report["archive"] = {"path": str(archive.resolve()), "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "scope",
                    "frames",
                    "frames_within_ik_tolerances",
                    "maximum_position_error_m",
                    "maximum_orientation_error_rad",
                    "maximum_rcm_axis_error_m",
                    "maximum_coordinate_rate_per_joint",
                    "archive",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
