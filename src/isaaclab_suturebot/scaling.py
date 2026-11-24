"""Measure concurrent physical scenes and write the prerequisite training gate.

This benchmark preserves the bundled Wound 1 mesh and solver tolerances. New
runs exercise separately actuated grippers and independent needles with physical
thread. It certifies concurrency/state integrity, not completed suturing or a
stable grasp under load. Failed runs never report healthy physics throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from isaaclab_suturebot.control import (
    DEFAULT_CONTROL_MODE,
    GRASP_OBSERVATION_FIELDS,
    action_dimension,
    control_contract,
    validate_control_mode,
)

GATE_SCHEMA_VERSION = 2
REQUIRED_CHECKS = (
    "eight_or_more_scenes",
    "distinct_worker_processes",
    "concurrent_worker_intervals",
    "finite_state",
    "positive_tetrahedral_volumes",
    "fixed_boundaries_preserved",
    "all_scenes_advanced",
    "distinct_action_response",
    "selective_reset_restores_time",
    "selective_reset_preserves_neighbors",
    "reset_restores_needle",
    "runtime_unchanged",
)


GRASP_REQUIRED_CHECKS = (
    "grasp_state_contract",
    "independent_rigid_body_state",
    "jaw_actuation_response",
    "reset_restores_grasp",
    "no_solver_failures",
)
GRASP_RESET_FIELDS = tuple(GRASP_OBSERVATION_FIELDS) + ("rigid_body_poses", "rigid_body_velocities", "thread_positions")


def grasp_state_checks(observations, geometry):
    """Check measured separate bodies/contact/thread, without inferring grasp success."""
    labels = geometry.get("rigid_body_labels", [])
    needle, gripper = geometry.get("needle_body_index"), geometry.get("gripper_body_index")
    layout_valid = bool(labels) and len(set(labels)) == len(labels) and len(labels) >= 4
    layout_valid &= type(needle) is int and type(gripper) is int and needle != gripper
    layout_valid &= (
        isinstance(needle, int)
        and isinstance(gripper, int)
        and 0 <= needle < len(labels)
        and 0 <= gripper < len(labels)
    )
    state_valid = True
    for item in observations:
        state_valid &= all(
            key in item and np.asarray(item[key]).shape == shape and np.isfinite(item[key]).all()
            for key, shape in GRASP_OBSERVATION_FIELDS.items()
        )
        force = np.asarray(item.get("jaw_contact_normal_force_n", []))
        state_valid &= force.shape == (2,) and bool(np.all(force >= 0))
        counts = np.asarray(item.get("jaw_contact_count", []))
        state_valid &= counts.shape == (2,) and bool(np.all(counts >= 0) and np.all(counts == np.floor(counts)))
        thread = np.asarray(item.get("thread_positions", []))
        state_valid &= (
            thread.ndim == 2 and thread.shape[-1:] == (3,) and len(thread) >= 2 and bool(np.isfinite(thread).all())
        )
        radius = item.get("thread_radius", np.nan)
        state_valid &= bool(np.isscalar(radius) and np.isfinite(radius) and radius > 0)
        poses = np.asarray(item.get("rigid_body_poses", []))
        twists = np.asarray(item.get("rigid_body_velocities", []))
        valid = (
            poses.shape == (len(labels), 7)
            and twists.shape == (len(labels), 6)
            and np.isfinite(poses).all()
            and np.isfinite(twists).all()
        )
        if layout_valid and valid:
            valid &= np.allclose(poses[needle], item["needle_pose"], atol=1e-7, rtol=0)
            valid &= np.allclose(poses[gripper], item["gripper_pose"], atol=1e-7, rtol=0)
            valid &= np.allclose(twists[needle], item["needle_velocity"], atol=1e-7, rtol=0)
            valid &= np.allclose(twists[gripper], item["gripper_velocity"], atol=1e-7, rtol=0)
        layout_valid &= bool(valid)
    return {"grasp_state_contract": bool(state_valid), "independent_rigid_body_state": bool(layout_valid)}


def _solver_root():
    spec = importlib.util.find_spec("newton_solver_suturebot")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the physical solver submodule before benchmarking")
    return Path(spec.origin).parent


def solver_fingerprint():
    """Hash solver Python sources so evidence cannot silently outlive code changes."""
    root = _solver_root()
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def physical_configuration(config):
    """Canonical physical workload; reset randomness may vary after benchmarking."""
    from newton_solver_suturebot.parallel import SutureSceneConfig

    values = asdict(config) if not isinstance(config, dict) else dict(config)
    defaults = asdict(SutureSceneConfig())
    if set(values) != set(defaults):
        raise ValueError("Gate configuration must contain every current physical scene configuration field")
    # Seed and free-air reset perturbations do not change solver resolution,
    # material properties, target pair, action scales or integration budgets.
    values.pop("seed")
    values.pop("reset_position_noise_m")
    values["device"] = str(values["device"])
    if values["asset"] is not None:
        values["asset"] = str(Path(values["asset"]).expanduser().resolve())
    return json.loads(json.dumps(values, allow_nan=False))


def asset_fingerprint(config):
    """Hash USD dependencies, region numbering and the active physical layout inputs."""
    from pxr import Sdf, UsdUtils

    values = asdict(config) if not isinstance(config, dict) else config
    asset_root = _solver_root() / "examples/assets"
    roots = {
        "phantom": Path(values.get("asset") or asset_root / "phantom_pad/phantom_regions.usd"),
        "needle": asset_root / "needle_insertion/needle.usda",
    }
    arguments = list(values.get("example_arguments", ()))
    # These overrides are parsed after SutureSceneConfig.asset by the worker.
    for i, argument in enumerate(arguments):
        for option, role in (("--asset", "phantom"), ("--needle-asset", "needle")):
            if argument == option:
                if i + 1 == len(arguments):
                    raise ValueError(f"Missing path after {option}")
                roots[role] = Path(arguments[i + 1])
            elif argument.startswith(option + "="):
                roots[role] = Path(argument.split("=", 1)[1])
    inventory = {}
    for role, root in roots.items():
        root = root.expanduser().resolve()
        if not root.is_file():
            raise FileNotFoundError(root)
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(root)))
        if unresolved:
            raise ValueError(f"Unresolved {role} USD dependencies: {unresolved}")
        paths = {Path(layer.realPath).resolve() for layer in layers}
        paths.update(Path(asset).resolve() for asset in assets)
        if role == "phantom":
            numbering = root.with_name("suturebot_region_map.json")
            if numbering.is_file():
                paths.add(numbering)
        for path in sorted(paths):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            # Relative identities make the bundled evidence portable between
            # a source checkout and its otherwise identical git submodule.
            inventory[f"{role}/{os.path.relpath(path, root.parent)}"] = digest
    if values.get("control_mode", "free_needle") == "physical_grasp":
        from newton_solver_suturebot._src.suturebot_layout import source_layout_asset_paths

        # The static RCM initializer reads JSON and NPZ directly. They are not
        # USD dependencies, but changing them changes the physical workload.
        for path in source_layout_asset_paths():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            inventory[f"layout/{path.relative_to(asset_root).as_posix()}"] = digest
    if not inventory:
        raise ValueError("Physical asset dependency inventory is empty")
    return {"files": inventory, "sha256": hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()}


def hardware_identity(device):
    """Identify the actual processor; CUDA ordinal alone is not hardware evidence."""
    import warp as wp

    selected = wp.get_device(str(device))
    result = {
        "machine": platform.machine(),
        "system": platform.system(),
        "host": platform.node(),
        "cpu_count": os.cpu_count(),
        "device": str(selected),
        "device_name": selected.name,
        "is_cuda": selected.is_cuda,
    }
    if selected.is_cuda:
        result.update(
            gpu_uuid=selected.uuid,
            gpu_arch=selected.arch,
            gpu_memory_bytes=selected.total_memory,
            cuda_driver=list(wp.get_cuda_driver_version() or ()),
        )
    return result


def runtime_identity(config):
    """Physics configuration, assets, dependencies and hardware used by a gate."""
    usd_distributions = importlib.metadata.packages_distributions().get("pxr", [])
    if not usd_distributions:
        raise RuntimeError("Cannot identify the installed USD distribution")
    dependencies = {
        name: importlib.metadata.version(name)
        for name in ("newton", "warp-lang", "mujoco", "mujoco-warp", "numpy", "newton-usd-schemas", *usd_distributions)
    }
    dependencies["python"] = platform.python_version()
    configuration = physical_configuration(config)
    return {
        "physical_configuration": configuration,
        "dependencies": dependencies,
        "hardware": hardware_identity(configuration["device"]),
        "assets": asset_fingerprint(config),
    }


def minimum_volume_ratio(points, rest, tetrahedra):
    def determinants(vertices):
        tet = vertices[tetrahedra].astype(np.float64)
        return np.linalg.det(tet[:, 1:] - tet[:, :1])

    return float(np.min(determinants(points) / determinants(rest)))


def validate_gate(path, *, num_envs=None, config=None, device=None):
    """Reject failed, incomplete, stale, or different-workload physical evidence.

    Fewer inference worlds are allowed after eight or more were demonstrated.
    Supplying the actual scene ``config`` binds native environment creation to
    the proven physical workload; reset seed/position perturbations may vary.
    """
    report = json.loads(Path(path).read_text())
    if (
        type(report.get("schema_version")) is not int
        or report["schema_version"] != GATE_SCHEMA_VERSION
        or report.get("passed") is not True
    ):
        raise ValueError(
            f"A successful version {GATE_SCHEMA_VERSION} physics scaling report is required; rerun benchmark"
        )
    if type(report.get("num_envs")) is not int or report["num_envs"] < 8:
        raise ValueError("The physics gate requires at least eight concurrent scenes")
    checks = report.get("checks")
    if (
        not isinstance(checks, dict)
        or not set(REQUIRED_CHECKS).issubset(checks)
        or any(value is not True for value in checks.values())
    ):
        raise ValueError("Scaling report must contain every required check as boolean true")
    if report.get("solver_fingerprint") != solver_fingerprint():
        raise ValueError("Solver sources changed after the scaling gate; rerun the benchmark")
    if num_envs is not None and (type(num_envs) is not int or not 1 <= num_envs <= report["num_envs"]):
        raise ValueError("Use a positive scene count no larger than the benchmarked scene count")
    if not isinstance(report.get("config"), dict) or not isinstance(report.get("runtime_identity"), dict):
        raise ValueError("Scaling report lacks physical configuration and runtime evidence")
    if device is not None and str(device) != report.get("device"):
        raise ValueError("Benchmark the requested physics device before use")
    gate_mode = validate_control_mode(report["config"].get("control_mode", "free_needle"))
    if gate_mode == "physical_grasp" and not set(GRASP_REQUIRED_CHECKS).issubset(checks):
        raise ValueError("Physical grasp scaling report lacks required separate-body, jaw, thread or reset checks")
    if report.get("control_contract", control_contract("free_needle")) != control_contract(gate_mode):
        raise ValueError("Scaling report control contract differs from its physical configuration")
    actual_config = report["config"] if config is None else config
    actual = runtime_identity(actual_config)
    if report["device"] != actual["physical_configuration"]["device"]:
        raise ValueError("Gate device differs from the physical scene configuration")
    if physical_configuration(report["config"]) != report["runtime_identity"].get("physical_configuration"):
        raise ValueError("Gate configuration metadata is inconsistent")
    if actual != report["runtime_identity"]:
        raise ValueError("Physics configuration, assets, dependencies or hardware changed; rerun the benchmark")
    ratios = np.asarray(report.get("minimum_volume_ratios", []), dtype=float)
    if ratios.shape != (report["num_envs"],) or not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("Gate must report a positive finite minimum tetrahedral volume for every world")
    for name in ("measured_steps", "warmup_steps", "vertices_per_scene", "tetrahedra_per_scene"):
        if type(report.get(name)) is not int or report[name] < (2 if name == "measured_steps" else 1):
            raise ValueError(f"Gate lacks a valid workload count: {name}")
    for name in ("measured_seconds", "environment_steps_per_second", "overlap_fraction"):
        if not isinstance(report.get(name), (int, float)) or not np.isfinite(report[name]) or report[name] <= 0:
            raise ValueError(f"Gate lacks a positive finite measurement: {name}")
    if report["overlap_fraction"] > 1:
        raise ValueError("Overlap fraction cannot exceed one")
    return report


def benchmark(
    *,
    num_envs=8,
    steps=120,
    warmup=8,
    device="cuda:0",
    output=Path("outputs/scaling.json"),
    control_mode=DEFAULT_CONTROL_MODE,
    substeps=4,
):
    from newton_solver_suturebot.parallel import ParallelSutureScenes, SutureSceneConfig

    if num_envs < 1 or steps < 2 or warmup < 1:
        raise ValueError("Use positive scene/warmup counts and at least two measured steps")
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Substeps must be a positive integer")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = SutureSceneConfig(device=device, control_mode=validate_control_mode(control_mode), substeps=substeps)
    source_before = solver_fingerprint()
    runtime_before = runtime_identity(config)
    started = time.perf_counter()
    with ParallelSutureScenes(config, num_envs=num_envs, log_dir=output.parent / "workers") as scenes:
        startup_seconds = time.perf_counter() - started
        initial = scenes.observe()
        geometry = scenes.geometry()
        zero = np.zeros((num_envs, action_dimension(control_mode)))
        for _ in range(warmup):
            scenes.step(zero)
        durations, overlaps = [], []
        grasp_checks = {key: True for key in ("grasp_state_contract", "independent_rigid_body_state")}
        jaw_motion = np.zeros(num_envs)
        jaw_target_motion = np.zeros(num_envs)
        previous = scenes.observe()
        solver_healthy = True
        for step in range(steps):
            action = zero.copy()
            # Different physically executed targets demonstrate independent
            # action/state buffers. Oscillation keeps this test above tissue.
            action[:, 0] = np.linspace(-0.25, 0.25, num_envs) * (1 if (step // 10) % 2 == 0 else -1)
            if control_mode == "physical_grasp":
                action[:, 6] = 0.05 * (1 if (step // 10) % 2 == 0 else -1)
            begin = time.perf_counter()
            observations = scenes.step(action)
            durations.append(time.perf_counter() - begin)
            solver_healthy &= all(
                not item["diagnostics"].get("failure_reason")
                and item["diagnostics"].get("status") != "failed"
                and item["diagnostics"].get("task_status") != "failed"
                for item in observations
            )
            if control_mode == "physical_grasp":
                current_checks = grasp_state_checks(observations, geometry)
                grasp_checks = {key: value and current_checks[key] for key, value in grasp_checks.items()}
                if current_checks["grasp_state_contract"]:
                    jaw_motion = np.maximum(
                        jaw_motion,
                        [
                            np.linalg.norm(np.asarray(item["jaw_position_rad"]) - before["jaw_position_rad"])
                            for item, before in zip(observations, previous, strict=True)
                        ],
                    )
                    jaw_target_motion = np.maximum(
                        jaw_target_motion,
                        [
                            np.linalg.norm(np.asarray(item["jaw_target_rad"]) - before["jaw_target_rad"])
                            for item, before in zip(observations, previous, strict=True)
                        ],
                    )
            previous = observations
            starts = [item["worker_started_ns"] for item in observations]
            ends = [item["worker_finished_ns"] for item in observations]
            # This establishes concurrent execution intervals, not concurrent
            # GPU kernel residency (which needs a profiler).
            overlaps.append(max(starts) < min(ends))
        final = scenes.observe()
        reset = scenes.reset([0])[0]
        after_reset = scenes.observe()

    rest = geometry["tissue_rest_positions"]
    fixed = geometry["fixed_particle_indices"]
    tets = geometry["tissue_tetrahedra"]
    ratios = [minimum_volume_ratio(item["tissue_positions"], rest, tets) for item in final]
    finite = all(
        np.isfinite(item[key]).all()
        for item in final
        for key in ("needle_pose", "needle_velocity", "tissue_positions", "tissue_velocities")
    )
    reset_fields = ("needle_pose", "needle_velocity", "target_pose", "tissue_positions", "tissue_velocities") + (
        GRASP_RESET_FIELDS if control_mode == "physical_grasp" else ()
    )
    unchanged = all(
        np.array_equal(final[index][key], after_reset[index][key])
        for index in range(1, num_envs)
        for key in reset_fields
    )
    expected_time = (warmup + steps) * config.frame_dt
    checks = {
        "eight_or_more_scenes": num_envs >= 8,
        "distinct_worker_processes": len({item["pid"] for item in final}) == num_envs,
        "concurrent_worker_intervals": bool(any(overlaps)),
        "finite_state": bool(finite),
        "positive_tetrahedral_volumes": min(ratios) > 0,
        "fixed_boundaries_preserved": all(
            np.array_equal(item["tissue_positions"][fixed], start["tissue_positions"][fixed])
            for item, start in zip(final, initial, strict=True)
        ),
        "all_scenes_advanced": all(
            np.isclose(item["diagnostics"]["physical_time_s"], expected_time, atol=1e-6) for item in final
        ),
        "distinct_action_response": bool(
            np.linalg.norm(
                final[0]["gripper_pose" if control_mode == "physical_grasp" else "needle_pose"][:3]
                - final[-1]["gripper_pose" if control_mode == "physical_grasp" else "needle_pose"][:3]
            )
            > 1e-8
        ),
        "selective_reset_restores_time": reset["diagnostics"]["physical_time_s"] == 0,
        "selective_reset_preserves_neighbors": unchanged,
        "reset_restores_needle": bool(np.allclose(reset["needle_pose"], initial[0]["needle_pose"], atol=1e-7)),
        "runtime_unchanged": source_before == solver_fingerprint() and runtime_before == runtime_identity(config),
    }
    if control_mode == "physical_grasp":
        checks.update(grasp_checks)
        checks["jaw_actuation_response"] = bool(np.all(jaw_motion > 1e-8) and np.all(jaw_target_motion > 1e-8))
        checks["reset_restores_grasp"] = all(
            np.allclose(reset[key], initial[0][key], rtol=0, atol=1e-7) for key in GRASP_RESET_FIELDS
        )
        checks["no_solver_failures"] = bool(solver_healthy)
    wall = sum(durations)
    passed = all(checks.values())
    report = {
        "schema_version": GATE_SCHEMA_VERSION,
        "control_contract": control_contract(control_mode),
        "created_utc": datetime.now(UTC).isoformat(),
        "passed": passed,
        "checks": checks,
        "num_envs": num_envs,
        "device": device,
        "platform": platform.platform(),
        "solver_fingerprint": source_before,
        "runtime_identity": runtime_before,
        "scope": geometry["scope"],
        "workload": (
            "independent physical needle/gripper bodies, finite Cartesian/jaw actuation and contacting thread; no grasp-load or insertion certificate"
            if control_mode == "physical_grasp"
            else "physical finite-force needle motion above full-resolution Wound 1 FEM; no insertion certificate"
        ),
        "config": asdict(config),
        "vertices_per_scene": len(rest),
        "tetrahedra_per_scene": len(tets),
        "measured_steps": steps,
        "warmup_steps": warmup,
        "startup_seconds": startup_seconds,
        "measured_seconds": wall,
        "environment_steps_per_second": num_envs * steps / wall if passed else None,
        "vector_steps_per_second": steps / wall if passed else None,
        "per_scene_realtime_factor": steps * config.frame_dt / wall if passed else None,
        "throughput_status": "healthy_gate_passed" if passed else "withheld_physical_gate_failed",
        "attempted_control_steps": steps,
        "physical_time_s_per_scene": [item["diagnostics"]["physical_time_s"] for item in final],
        "step_seconds_median": float(np.median(durations)),
        "step_seconds_p95": float(np.percentile(durations, 95)),
        "overlap_fraction": float(np.mean(overlaps)),
        "minimum_volume_ratios": ratios,
        "maximum_fixed_displacement_m": max(
            float(np.max(np.abs(item["tissue_positions"][fixed] - start["tissue_positions"][fixed])))
            for item, start in zip(final, initial, strict=True)
        ),
        "rest_to_state_rounding_m": float(np.max(np.abs(initial[0]["tissue_positions"] - rest))),
        "scene_diagnostics": [item["diagnostics"] for item in final],
    }
    if control_mode == "physical_grasp":
        report["grasp_measurements"] = {
            "maximum_observed_jaw_step_rad": jaw_motion.tolist(),
            "maximum_commanded_jaw_step_rad": jaw_target_motion.tolist(),
            "jaw_contact_normal_force_n": [np.asarray(item["jaw_contact_normal_force_n"]).tolist() for item in final],
            "body_labels": geometry["rigid_body_labels"],
        }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-mode", choices=("free_needle", "physical_grasp"), default=DEFAULT_CONTROL_MODE)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--substeps", type=int, default=4, help="Nominal coupled physics intervals per control frame")
    parser.add_argument("--output", type=Path, default=Path("outputs/scaling.json"))
    args = parser.parse_args()
    report = benchmark(**vars(args))
    print(json.dumps({key: report[key] for key in ("passed", "checks", "environment_steps_per_second", "num_envs")}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
