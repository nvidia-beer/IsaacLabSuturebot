"""Validate local checkpoint task identity before distillation or evaluation."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from isaaclab_suturebot.control import (
    DEFAULT_CONTROL_MODE,
    action_dimension,
    control_contract,
    teacher_dimension,
    validate_control_mode,
)

STAGES = ("approach", "insert", "exit", "extract")
CONTROLLERS = ("teacher", "student", "student_evaluation")
PHYSICS_IDENTITY_FIELDS = ("physical_configuration", "assets", "dependencies")
STUDENT_INPUTS = ("stereo", "stereo-command")
RENDER_APPEARANCES = ("surgical", "minimal")
LEGACY_RENDER_APPEARANCE = {"mode": "minimal", "version": 1}


def checkpoint_control_contract(metadata):
    """Missing identity means the original six-action free-needle task only."""
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint control metadata must be a dictionary")
    environment = metadata.get("environment_configuration", {})
    runtime = metadata.get("runtime_identity", {})
    if not isinstance(environment, dict) or not isinstance(runtime, dict):
        raise ValueError(
            "Checkpoint control configuration requires dictionary runtime provenance and environment metadata"
        )
    physical = runtime.get("physical_configuration", {})
    if not isinstance(physical, dict):
        raise ValueError("Checkpoint physical configuration must be a dictionary")
    declared = [mapping["control_mode"] for mapping in (metadata, environment, physical) if "control_mode" in mapping]
    mode = validate_control_mode(declared[0] if declared else "free_needle")
    if any(value != mode for value in declared):
        raise ValueError("Checkpoint control mode conflicts with environment or physical configuration")
    expected = control_contract(mode)
    recorded = metadata.get("control_contract")
    if recorded is not None and recorded != expected:
        raise ValueError("Checkpoint action/observation control contract is incompatible")
    if mode == "physical_grasp" and recorded is None:
        raise ValueError("Physical grasp checkpoint requires an explicit action/observation control contract")
    for key, size in (
        ("action_space", action_dimension(mode)),
        ("observation_space", teacher_dimension(mode)),
        ("state_space", teacher_dimension(mode)),
    ):
        if key in environment and environment[key] != size:
            raise ValueError(f"Checkpoint {key} conflicts with its control mode")
    return expected


def configure_control(cfg, metadata=None, *, control_mode=None):
    """Select fresh grasp control or restore the checkpoint's exact legacy/new task."""
    recorded = checkpoint_control_contract(metadata)["control_mode"] if metadata is not None else None
    mode = validate_control_mode(control_mode if control_mode is not None else recorded or DEFAULT_CONTROL_MODE)
    if recorded is not None and mode != recorded:
        raise ValueError("Requested control mode differs from checkpoint; cross-mode policy transfer is unsupported")
    if mode == "physical_grasp" and metadata is not None:
        import math

        threshold = metadata.get("environment_configuration", {}).get("grasp_contact_force_threshold_n", 1e-5)
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("Checkpoint grasp contact force threshold must be finite and positive")
        cfg.grasp_contact_force_threshold_n = float(threshold)
    cfg.control_mode = mode
    cfg.action_space = action_dimension(mode)
    cfg.observation_space = cfg.state_space = teacher_dimension(mode)
    return control_contract(mode)


def _validate_render_appearance(appearance):
    if not isinstance(appearance, dict) or appearance.get("mode") not in RENDER_APPEARANCES:
        raise ValueError("Render appearance must declare a surgical or minimal mode")
    if (
        type(appearance.get("version")) is not int
        or appearance["version"] not in (1, 2)
        or (appearance["version"] == 2 and appearance["mode"] != "surgical")
    ):
        raise ValueError("Unsupported render appearance version")
    return deepcopy(appearance)


def render_appearance_contract(metadata):
    """Old students saw only the regional tissue and needle, regardless of new defaults."""
    camera = metadata.get("camera", {})
    environment = metadata.get("environment_configuration", {})
    if not isinstance(camera, dict) or not isinstance(environment, dict):
        raise ValueError("Checkpoint render appearance requires dictionary camera and environment metadata")
    appearance = _validate_render_appearance(camera.get("render_appearance", LEGACY_RENDER_APPEARANCE))
    mode = checkpoint_control_contract(metadata)["control_mode"]
    if appearance["mode"] == "surgical" and appearance["version"] != (2 if mode == "physical_grasp" else 1):
        raise ValueError("Surgical render appearance version conflicts with checkpoint control mode")
    if environment.get("render_appearance", appearance["mode"]) != appearance["mode"]:
        raise ValueError("Checkpoint render appearance conflicts with its environment configuration")
    return appearance


def configure_render_appearance(cfg, metadata=None, *, appearance=None):
    """Restore student appearance; fresh students and nonvisual teachers use the new default."""
    if appearance is not None and appearance not in RENDER_APPEARANCES:
        raise ValueError("Render appearance must be surgical or minimal")
    recorded = render_appearance_contract(metadata) if metadata and metadata.get("mode") == "student" else None
    if recorded is not None and appearance is not None and appearance != recorded["mode"]:
        raise ValueError("Requested render appearance differs from the student checkpoint")
    cfg.render_appearance = (
        appearance
        if appearance is not None
        else recorded["mode"]
        if recorded
        else getattr(cfg, "render_appearance", "surgical")
    )
    if cfg.render_appearance not in RENDER_APPEARANCES:
        raise ValueError("Render appearance must be surgical or minimal")
    return cfg.render_appearance


def teacher_action_history_contract(metadata=None):
    """Read the teacher-state contract, preserving legacy action-history inputs."""
    if metadata is None:
        return True
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint teacher observation metadata must be a dictionary")
    environment = metadata.get("environment_configuration", {})
    if not isinstance(environment, dict):
        raise ValueError("Checkpoint environment configuration must be a dictionary")
    declared = [
        mapping["teacher_action_history"] for mapping in (metadata, environment) if "teacher_action_history" in mapping
    ]
    if any(type(value) is not bool for value in declared):
        raise ValueError("Checkpoint teacher_action_history must be boolean")
    if declared and any(value != declared[0] for value in declared[1:]):
        raise ValueError("Checkpoint teacher action-history contract conflicts with its environment configuration")
    return declared[0] if declared else True


def configure_teacher_observations(cfg, metadata=None, *, teacher_action_history=None):
    """Restore teacher inputs for PPO, distillation and evaluation before launch.

    Checkpoints without this field used action history. Explicit overrides are
    permitted only without a checkpoint or when they match its saved contract.
    """
    recorded = teacher_action_history_contract(metadata)
    if teacher_action_history is not None:
        if type(teacher_action_history) is not bool:
            raise ValueError("teacher_action_history must be boolean")
        if metadata is not None and teacher_action_history != recorded:
            raise ValueError("Requested teacher action-history contract differs from checkpoint")
        cfg.teacher_action_history = teacher_action_history
    elif metadata is not None:
        cfg.teacher_action_history = recorded
    if type(cfg.teacher_action_history) is not bool:
        raise ValueError("teacher_action_history must be boolean")
    return cfg.teacher_action_history


def configure_camera(cfg, metadata=None, *, image_size=None, distance_scale=None):
    """Restore a student's recorded image setup unless explicitly overridden.

    Teacher checkpoints impose no camera settings on a newly created student.
    Numerical camera validation still runs after rendering initializes.
    """
    import math

    configure_render_appearance(cfg, metadata)
    if metadata is not None and metadata.get("mode") == "student":
        camera = metadata.get("camera", {})
        environment = metadata.get("environment_configuration", {})
        cfg.image_width = camera.get("width", environment.get("image_width", cfg.image_width))
        cfg.image_height = camera.get("height", environment.get("image_height", cfg.image_height))
        cfg.stereo_history = camera.get("stereo_history", environment.get("stereo_history", 1))
        # The original wide camera predates this explicit configuration field.
        cfg.camera_distance_scale = environment.get("camera_distance_scale", 1.0)
    if image_size is not None:
        cfg.image_width, cfg.image_height = image_size
    if distance_scale is not None:
        cfg.camera_distance_scale = distance_scale
    if any(type(value) is not int or value < 8 for value in (cfg.image_width, cfg.image_height)):
        raise ValueError("Image width and height must be integers of at least eight pixels")
    if not math.isfinite(cfg.camera_distance_scale) or cfg.camera_distance_scale <= 0:
        raise ValueError("Camera distance scale must be finite and positive")
    if type(cfg.stereo_history) is not int or cfg.stereo_history not in (1, 2):
        raise ValueError("Stereo history must have one or two frames")


def stereo_observation_metadata(camera, history, *, appearance=None):
    """Bind numerical cameras to the exact image stack consumed by the policy."""
    if type(history) is not int or history < 1:
        raise ValueError("Stereo history must be a positive integer")
    return {
        **camera,
        "render_appearance": _validate_render_appearance(
            LEGACY_RENDER_APPEARANCE if appearance is None else appearance
        ),
        "stereo_history": history,
        "observation_channel_order": [
            f"t{frame - history + 1}:{eye}:{channel}"
            for frame in range(history)
            for eye in ("left", "right")
            for channel in ("r", "g", "b")
        ],
        "observation_dtype": "float32",
        "pixel_scale": 1.0 / 255,
    }


def validate_student_camera(metadata, actual):
    """Reject a resumed/evaluated student's changed optics or preprocessing."""
    if metadata["mode"] == "teacher":
        return
    import numpy as np

    recorded = metadata.get("camera")
    if not isinstance(recorded, dict):
        raise ValueError("Student checkpoint lacks numerical camera calibration")
    environment = metadata.get("environment_configuration", {})
    if not isinstance(environment, dict):
        raise ValueError("Student checkpoint lacks valid environment configuration")
    history = recorded.get("stereo_history", environment.get("stereo_history", 1))
    appearance = _validate_render_appearance(actual.get("render_appearance"))
    if render_appearance_contract(metadata) != appearance:
        raise ValueError("Student checkpoint render appearance differs from the actual renderer")
    defaults = stereo_observation_metadata({}, history)
    defaults.pop("render_appearance")
    for key, default in {"camera_order": ["left", "right"], **defaults}.items():
        if recorded.get(key, default) != actual.get(key):
            raise ValueError(f"Student checkpoint camera observation contract differs: {key}")
    for key in ("width", "height", "optical_convention"):
        if key not in recorded or recorded[key] != actual.get(key):
            raise ValueError(f"Student checkpoint camera calibration differs: {key}")
    for key, shape, tolerance in (
        ("poses_camera_to_world_xyzw", (2, 7), 1e-7),
        ("intrinsics", (2, 3, 3), 1e-5),
        ("opencv_distortion", (2, 12), 1e-7),
        ("world_from_recording", (4, 4), 1e-7),
    ):
        left, right = recorded.get(key), actual.get(key)
        if key == "world_from_recording" and left is None and right is None:
            continue
        left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
        if (
            left.shape != shape
            or right.shape != shape
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
            or not np.allclose(left, right, rtol=0, atol=tolerance)
        ):
            raise ValueError(f"Student checkpoint camera calibration differs: {key}")


def student_input_contract(metadata):
    """Read explicit input identity or infer an older checkpoint's recorded groups."""
    explicit = metadata.get("student_inputs")
    runner = metadata.get("runner_configuration")
    groups = runner.get("obs_groups") if isinstance(runner, dict) else None
    selected = groups.get("student") if isinstance(groups, dict) else None
    inferred = None
    if selected == ["stereo_rgb"]:
        inferred = "stereo"
    elif selected == ["stereo_rgb", "proprioception"]:
        inferred = "stereo-command"
    if explicit is not None and explicit not in STUDENT_INPUTS:
        raise ValueError("Student checkpoint declares an unrecognized input contract")
    if explicit is not None and selected is not None and inferred != explicit:
        raise ValueError("Student checkpoint input contract conflicts with its recorded observation groups")
    contract = explicit if explicit is not None else inferred
    if contract is None:
        raise ValueError("Student checkpoint lacks an input contract and recognized runner observation groups")
    return contract


def checkpoint_metadata(path):
    import torch

    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a runner state dictionary")
    metadata = payload.get("infos")
    metadata_source = "embedded_infos"
    if metadata is None:
        sidecar = path.parent / "run.json"
        if not sidecar.is_file():
            raise ValueError("Checkpoint lacks task metadata; use a checkpoint produced by suturebot-train")
        metadata = json.loads(sidecar.read_text())
        metadata_source = "sidecar_run_json"
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint task metadata must be a dictionary")
    if metadata.get("stage") not in STAGES:
        raise ValueError("Checkpoint has no recognized curriculum stage")
    if metadata.get("mode") not in ("teacher", "student"):
        raise ValueError("Checkpoint has no recognized policy type")
    model_keys = (
        ("actor_state_dict",)
        if metadata["mode"] == "teacher"
        else (
            "student_state_dict",
            "teacher_state_dict",
        )
    )
    if any(not isinstance(payload.get(key), dict) for key in model_keys):
        raise ValueError("Checkpoint model payload does not match its declared policy type")
    if metadata["mode"] == "teacher" and any(key in payload for key in ("student_state_dict", "teacher_state_dict")):
        raise ValueError("Teacher checkpoint contains an ambiguous distillation model payload")
    if metadata["mode"] == "student" and "actor_state_dict" in payload:
        raise ValueError("Student checkpoint contains an ambiguous teacher actor payload")
    iteration = payload.get("iter")
    if iteration is not None and (type(iteration) is not int or iteration < 0):
        raise ValueError("Checkpoint iteration index must be a nonnegative integer")
    selected_training = {
        "metadata_source": metadata_source,
        "iteration_index_zero_based": iteration,
        "completed_updates": None,
        "completed_updates_source": None,
        "teacher_guidance": None,
    }
    guidance = payload.get("teacher_guidance")
    if guidance is not None:
        if not isinstance(guidance, dict):
            raise ValueError("Checkpoint teacher guidance must be a dictionary")
        completed = guidance.get("completed_updates")
        if completed is not None and (type(completed) is not int or completed < 0):
            raise ValueError("Checkpoint guidance completed updates must be a nonnegative integer")
        selected_training["teacher_guidance"] = deepcopy(guidance)
        if completed is not None:
            selected_training["completed_updates"] = completed
            selected_training["completed_updates_source"] = "payload.teacher_guidance.completed_updates"
    # RSL's iteration label alone is ambiguous before/after an interrupted
    # update. A periodic checkpoint's sidecar may also describe a later run
    # state. Keep those historical fields intact and expose payload facts
    # separately instead of inferring a PPO completion count from iter + 1.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        **metadata,
        "validated_checkpoint_sha256": digest,
        "validated_checkpoint_filename": path.name,
        "validated_replay_distillation_payload": "replay_distillation" in payload,
        "validated_checkpoint_training": selected_training,
    }


def validate_checkpoint(
    path,
    *,
    stage,
    controller,
    solver_fingerprint,
    allow_stage_transfer=False,
    runtime_identity=None,
    camera_source=None,
    student_inputs=None,
    teacher_action_history=None,
    render_appearance=None,
    control_mode=None,
):
    """Bind learned policies to their task, physical workload, and camera source.

    A teacher can initialize a later curriculum stage or a new camera student.
    A resumed/evaluated student retains its camera source. Hardware can change
    after a fresh scaling gate; physical configuration, assets, and dependency
    versions must still match the checkpoint's recorded runtime.
    """
    if stage not in STAGES or controller not in CONTROLLERS:
        raise ValueError("Checkpoint validation requires a recognized stage and controller")
    if allow_stage_transfer and controller != "teacher":
        raise ValueError("Only a state teacher can explicitly transfer curriculum stages")
    if not isinstance(solver_fingerprint, str) or not solver_fingerprint:
        raise ValueError("Current solver fingerprint must be a nonempty string")
    if camera_source is not None and camera_source not in ("auto", "recording"):
        raise ValueError("Checkpoint validation requires a recognized camera source")
    if student_inputs is not None and student_inputs not in STUDENT_INPUTS:
        raise ValueError("Checkpoint validation requires recognized student inputs")
    if render_appearance is not None and render_appearance not in RENDER_APPEARANCES:
        raise ValueError("Checkpoint validation requires a recognized render appearance")
    metadata = checkpoint_metadata(path)
    recorded_control = checkpoint_control_contract(metadata)
    if control_mode is not None and validate_control_mode(control_mode) != recorded_control["control_mode"]:
        raise ValueError("Requested control mode differs from checkpoint; cross-mode policy transfer is unsupported")
    if metadata["mode"] == "student":
        recorded_appearance = render_appearance_contract(metadata)
        if render_appearance is not None and render_appearance != recorded_appearance["mode"]:
            raise ValueError("Requested render appearance differs from the student checkpoint")
    recorded_action_history = teacher_action_history_contract(metadata)
    if teacher_action_history is not None:
        if type(teacher_action_history) is not bool:
            raise ValueError("Requested teacher_action_history must be boolean")
        if teacher_action_history != recorded_action_history:
            raise ValueError("Checkpoint teacher action-history contract differs from requested observations")
    if metadata["stage"] != stage and not allow_stage_transfer:
        raise ValueError(f"Checkpoint stage {metadata['stage']!r} does not match requested stage {stage!r}")
    if controller == "teacher" and metadata["mode"] != "teacher":
        raise ValueError("A student checkpoint cannot be used as a state teacher")
    if controller == "student_evaluation" and metadata["mode"] != "student":
        raise ValueError("Evaluate a distilled student checkpoint, not an undistilled teacher")
    if metadata.get("solver_fingerprint") != solver_fingerprint:
        raise ValueError("Checkpoint physics sources differ from the current gate; retrain for this solver version")
    if runtime_identity is not None:
        recorded = metadata.get("runtime_identity")
        if not isinstance(runtime_identity, dict) or not isinstance(recorded, dict):
            raise ValueError("Checkpoint lacks physical runtime provenance")
        for field in PHYSICS_IDENTITY_FIELDS:
            if field not in runtime_identity or field not in recorded or runtime_identity[field] != recorded[field]:
                raise ValueError(f"Checkpoint {field} differs from the current physical workload")
    if metadata["mode"] == "student" and camera_source is not None and metadata.get("camera_source") != camera_source:
        raise ValueError("Student checkpoint camera source differs from the requested camera source")
    if metadata["mode"] == "student" and student_inputs is not None:
        if student_input_contract(metadata) != student_inputs:
            raise ValueError("Student checkpoint input contract differs from the requested student inputs")
    return metadata
