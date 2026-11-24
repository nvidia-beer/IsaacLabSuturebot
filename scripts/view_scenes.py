"""Run procedural gripper-driven insertion in one or more Newton scenes."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from isaaclab_suturebot.playback import fit_inspection_camera


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Scenes to display; more than one requires --gate.",
    )
    result.add_argument(
        "--gate",
        type=Path,
        default=Path("outputs/scaling.json"),
        help="Matching scaling report for multiple scenes.",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument(
        "--substeps",
        type=int,
        default=4,
        help="Nominal coupled physics intervals per control frame; parallel viewing needs a matching gate.",
    )
    result.add_argument("--controller", choices=("procedural", "hold"), default="procedural")
    result.add_argument(
        "--speed",
        type=float,
        default=0.003,
        help="Procedural needle arc speed in metres/second.",
    )
    result.add_argument(
        "--settle-seconds",
        type=float,
        default=0.5,
        help="Initial closed-jaw settling time.",
    )
    result.add_argument(
        "--lift-height",
        type=float,
        default=0.0005,
        help="Embedded-needle lift along the entry normal, in metres (0 to 0.002); 0 disables it.",
    )
    result.add_argument(
        "--spacing",
        type=float,
        default=0.45,
        help="Display spacing in metres; physics is unchanged.",
    )
    result.add_argument("--width", type=int, default=1280)
    result.add_argument("--height", type=int, default=900)
    result.add_argument(
        "--vsync",
        action="store_true",
        help="Synchronize display swaps with the monitor; may limit simulation speed.",
    )
    result.add_argument(
        "--paused",
        action="store_true",
        help="Start paused; Space resumes and period single-steps.",
    )
    result.add_argument(
        "--steps",
        type=int,
        help="Close after this many physics steps; otherwise run until closed.",
    )
    result.add_argument(
        "--screenshot",
        type=Path,
        help="Save the last viewport as PNG; requires --steps.",
    )
    return result


def validate_options(args):
    if min(args.num_envs, args.width, args.height) < 1:
        raise ValueError("Scene count and window dimensions must be positive")
    if args.substeps < 1:
        raise ValueError("Substeps must be positive")
    if not math.isfinite(args.spacing) or args.spacing < 0.4:
        raise ValueError("Spacing must be finite and at least 0.4 metres to separate the support surfaces")
    if not math.isfinite(args.speed) or args.speed <= 0:
        raise ValueError("Procedural speed must be finite and positive")
    if not math.isfinite(args.settle_seconds) or args.settle_seconds < 0:
        raise ValueError("Settling time must be finite and nonnegative")
    lift_height = getattr(args, "lift_height", 0.0)
    if not math.isfinite(lift_height) or not 0 <= lift_height <= 0.002:
        raise ValueError("Lift height must be finite and between 0 and 0.002 metres")
    if args.steps is not None and args.steps < 1:
        raise ValueError("Steps must be positive")
    if args.screenshot is not None and (args.steps is None or args.screenshot.suffix.lower() != ".png"):
        raise ValueError("A screenshot requires --steps and a .png filename")


def make_controller(args, geometry, config):
    """Build the shared physical controller without requiring a viewer or GPU."""
    if args.controller == "hold":
        return None
    from isaaclab_suturebot.procedural import ProceduralGraspController

    return ProceduralGraspController(
        geometry,
        config,
        speed=args.speed,
        settle_seconds=args.settle_seconds,
        lift_height=getattr(args, "lift_height", 0.0),
    )


def scene_config(args):
    """Use the same physical intervals for worker creation and gate validation."""
    from newton_solver_suturebot.parallel import SutureSceneConfig

    return SutureSceneConfig(device=args.device, control_mode="physical_grasp", substeps=args.substeps)


def validate_viewer_gate(args, config):
    """Allow one-scene development; retain the scaling prerequisite for parallel viewing."""
    if args.num_envs == 1:
        return
    from isaaclab_suturebot.scaling import validate_gate

    validate_gate(args.gate, num_envs=args.num_envs, config=config)


def framing_points(scene, geometry, observations, offsets):
    """Frame the full pad, support, thread and tool CAD in every displayed world."""
    rest = scene.surface.rest_positions
    center = (rest.min(0) + rest.max(0)) / 2
    center[2] = rest[:, 2].min() - 0.002
    support = center + np.array([[-0.2, -0.2, -0.001], [0.2, 0.2, 0.001]])
    meshes = [(scene.needle_body, scene.needle.meshes[0])]
    if hasattr(scene, "tool_parts"):
        # Articulated parts are already in each moving body's local frame.
        for parts in scene.tool_parts:
            meshes.extend(parts)
    else:
        for assembly, asset in zip(geometry["grippers"], scene.assets, strict=True):
            for mesh in asset.meshes:
                body = assembly["palm_body_index"]
                if mesh.name in ("jaw1", "jaw2"):
                    body = assembly["jaw_body_indices"][int(mesh.name[-1]) - 1]
                meshes.append((body, mesh))
    trocar_bounds = [
        np.asarray(assembly["trocar_pose"][:3]) + np.array([[-0.008] * 3, [0.008] * 3])
        for assembly in geometry["grippers"]
        if "trocar_pose" in assembly
    ]
    bounds = []
    for observation, offset in zip(observations, offsets, strict=True):
        points = [
            rest,
            support,
            observation["tissue_positions"],
            observation["thread_positions"],
            *trocar_bounds,
        ]
        poses = np.asarray(observation["rigid_body_poses"])
        for body, mesh in meshes:
            xyz, quat = poses[body, :3], poses[body, 3:]
            cross = 2 * np.cross(quat[:3], mesh.vertices)
            points.append(mesh.vertices + quat[3] * cross + np.cross(quat[:3], cross) + xyz)
        vertices = np.concatenate(points)
        low, high = vertices.min(0) + offset, vertices.max(0) + offset
        # All eight corners, including the two mixed XY corners of the support.
        bounds.extend([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    return np.asarray(bounds)


def update_scene(scene, state, observations, *, particle_offsets=None):
    for index, observation in enumerate(observations):
        diagnostics = observation["diagnostics"]
        if (
            diagnostics.get("failure_reason")
            or diagnostics.get("task_status") == "failed"
            or diagnostics.get("status") == "failed"
        ):
            raise RuntimeError(f"Scene {index} failed: {diagnostics}")
    positions = np.asarray([item["tissue_positions"] for item in observations], dtype=np.float32)
    poses = np.asarray([item["needle_pose"] for item in observations], dtype=np.float32)
    if not np.isfinite(positions).all() or not np.isfinite(poses).all():
        raise ValueError("Cannot display nonfinite physical state")
    # Add soft-mesh world offsets to the existing host display snapshot before
    # its one upload. Reading the uploaded GPU mesh back here stalls every frame.
    scene.update(state, observations, positions, poses, particle_offsets=particle_offsets)


def run_viewer(
    viewer,
    pool,
    scene,
    state,
    observations,
    *,
    controller=None,
    particle_offsets=None,
    steps=None,
    screenshot=None,
):
    """Send gripper commands to workers; the render model only copies their state."""
    reset_pending = False

    def request_reset():
        nonlocal reset_pending
        reset_pending = True

    viewer.set_reset_callback(request_reset)
    actions = np.zeros((pool.num_envs, pool.config.action_dimension), dtype=np.float32)
    completed = 0
    last_phases = None
    while viewer.is_running():
        if reset_pending:
            observations = pool.reset()
            update_scene(scene, state, observations, particle_offsets=particle_offsets)
            reset_pending = False
        if viewer.should_step():
            if controller is not None:
                actions = controller(observations)
                progress = controller.report()
                phases = tuple((item["env_id"], item["phase"], item["reason"]) for item in progress)
                if phases != last_phases:
                    labels = [
                        f"{item['env_id']}: {item['phase']}" + (f" ({item['reason']})" if item["reason"] else "")
                        for item in progress
                    ]
                    print("Procedural insertion: " + "; ".join(labels), flush=True)
                    last_phases = phases
            observations = pool.step(actions)
            update_scene(scene, state, observations, particle_offsets=particle_offsets)
            completed += 1
        viewer.begin_frame(float(observations[0]["diagnostics"]["physical_time_s"]))
        viewer.log_state(state)
        viewer.end_frame()  # Poll window input even when physics is paused.
        if steps is not None and completed >= steps:
            if screenshot is not None and viewer.is_running():
                from PIL import Image

                screenshot.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(viewer.get_frame(render_ui=False).numpy()).save(screenshot)
                print(f"Viewport saved to {screenshot}", flush=True)
            break
    result = {
        "num_envs": pool.num_envs,
        "control_steps": completed,
        "physical_time_s": [item["diagnostics"]["physical_time_s"] for item in observations],
    }
    if controller is not None:
        result["procedural"] = controller.report()
        result["scene_diagnostics"] = [
            {
                key: item["diagnostics"].get(key)
                for key in (
                    "entry_count",
                    "exit_count",
                    "maximum_deformation_m",
                    "maximum_interface_force_N",
                    "failure_reason",
                )
            }
            for item in observations
        ]
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        validate_options(args)
    except ValueError as error:
        cli.error(str(error))
    if not os.environ.get("DISPLAY"):
        cli.error("Run from a local desktop terminal; Docker needs --gui before view")

    import newton
    import warp as wp
    from newton.viewer import ViewerGL
    from newton_solver_suturebot.parallel import ParallelSutureScenes

    from isaaclab_suturebot.physical_surgical_render import PhysicalSurgicalRenderScene

    config = scene_config(args)
    try:
        validate_viewer_gate(args, config)
    except (ValueError, OSError) as error:
        cli.error(
            f"{error}. Run the matching scale command first "
            f"(Docker: ./docker/run.sh --mps scale --num-envs {max(8, args.num_envs)} "
            f"--substeps {args.substeps} --output {args.gate})."
        )
    log_root = Path(".cache/viewer")
    log_root.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="workers-", dir=log_root))
    print(f"Starting {args.num_envs} physical scenes; worker logs: {logs}", flush=True)
    with ParallelSutureScenes(config, num_envs=args.num_envs, log_dir=logs) as pool:
        observations, geometry = pool.observe(), pool.geometry()
        controller = make_controller(args, geometry, config)
        builder = newton.ModelBuilder(up_axis="Z")
        scene = PhysicalSurgicalRenderScene(builder, geometry, args.num_envs, args.device)
        model = builder.finalize(device=args.device)
        state = model.state()
        update_scene(scene, state, observations)
        # Host buffer transfers also work when CUDA/GL interop is unavailable under MPS.
        viewer = ViewerGL(
            width=args.width,
            height=args.height,
            vsync=args.vsync,
            paused=args.paused,
            enable_cuda_interop=ViewerGL.CudaInterop.NONE,
        )
        try:
            viewer.set_model(model)
            viewer.set_world_offsets((args.spacing, args.spacing, 0.0))
            viewer.picking_enabled = False  # This render model mirrors authoritative worker states.
            viewer.show_particles = False
            particle_offsets = viewer.world_offsets.numpy()[model.particle_world.numpy()]
            update_scene(scene, state, observations, particle_offsets=particle_offsets)
            points = framing_points(scene, geometry, observations, viewer.world_offsets.numpy())
            focal_length = 12.0
            viewer.camera.fov = math.degrees(2 * math.atan(15.2908 / (2 * focal_length)))
            # Face both trocar ports from the front instead of looking along a shaft.
            eye, target = fit_inspection_camera(
                points,
                width=args.width,
                height=args.height,
                focal_length=focal_length,
                view_direction=(0.0, -1.0, 0.65),
            )
            viewer.set_camera(wp.vec3(eye))
            viewer.camera.look_at(target)
            print(
                "Space: pause/resume | .: single step | Reset button: reset all scenes | Esc: close",
                flush=True,
            )
            result = run_viewer(
                viewer,
                pool,
                scene,
                state,
                observations,
                controller=controller,
                particle_offsets=particle_offsets,
                steps=args.steps,
                screenshot=args.screenshot,
            )
            print(json.dumps(result), flush=True)
        finally:
            viewer.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
