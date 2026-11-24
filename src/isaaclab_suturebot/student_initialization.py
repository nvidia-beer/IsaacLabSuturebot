"""Explicit student-weight transfer while retaining a separately selected teacher."""

from __future__ import annotations

import hashlib
from pathlib import Path

from isaaclab_suturebot.checkpoints import (
    checkpoint_control_contract,
    checkpoint_metadata,
    configure_camera,
    configure_control,
    configure_teacher_observations,
    validate_checkpoint,
)


def validate_student_initial_checkpoint(
    path,
    *,
    mode,
    teacher_metadata,
    solver_fingerprint,
    runtime_identity,
    camera_source,
    student_inputs,
):
    """Validate the prior student at its own stage; primary task checks still apply."""
    if mode != "student":
        raise ValueError("--student-initial-checkpoint requires --mode student")
    if not isinstance(teacher_metadata, dict) or teacher_metadata.get("mode") != "teacher":
        raise ValueError("--student-initial-checkpoint requires a primary --checkpoint containing a teacher")
    source = checkpoint_metadata(path)
    return validate_checkpoint(
        path,
        stage=source["stage"],
        controller="student_evaluation",
        solver_fingerprint=solver_fingerprint,
        runtime_identity=runtime_identity,
        camera_source=camera_source,
        student_inputs=student_inputs,
        control_mode=checkpoint_control_contract(teacher_metadata)["control_mode"],
    )


def configure_student_initialization(cfg, teacher_metadata, student_metadata, *, image_size=None, distance_scale=None):
    """Take optics from the prior student and teacher-state masking from the teacher."""
    if teacher_metadata.get("mode") != "teacher" or student_metadata.get("mode") != "student":
        raise ValueError("Student initialization needs separate teacher and student checkpoints")
    if checkpoint_control_contract(teacher_metadata) != checkpoint_control_contract(student_metadata):
        raise ValueError("Teacher and initial student control contracts differ")
    configure_control(cfg, teacher_metadata)
    configure_camera(cfg, student_metadata, image_size=image_size, distance_scale=distance_scale)
    configure_teacher_observations(cfg, teacher_metadata)


def verify_checkpoint_unchanged(path, metadata):
    """Bind the subsequently loaded weights to the file already validated."""
    expected = metadata.get("validated_checkpoint_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Checkpoint must be validated before student initialization")
    with Path(path).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint changed after validation: {path}")


def load_student_initial_weights(runner, path, metadata):
    """Load only student model/normalizer state into a fresh distillation run.

    The primary teacher must already have been loaded. The previous student's
    teacher, optimizer and iteration are deliberately excluded from this load.
    """
    if metadata.get("mode") != "student" or not runner.alg.teacher_loaded:
        raise ValueError("Load the primary teacher before the initial student weights")
    if runner.current_learning_iteration != 0 or runner.alg.optimizer.state:
        raise ValueError("Student weight transfer requires a fresh optimizer and iteration zero")
    verify_checkpoint_unchanged(path, metadata)
    runner.load(
        str(path),
        load_cfg={"student": True, "teacher": False, "optimizer": False, "iteration": False},
        strict=True,
        map_location=runner.device,
    )
    verify_checkpoint_unchanged(path, metadata)
    if runner.current_learning_iteration != 0 or runner.alg.optimizer.state or not runner.alg.teacher_loaded:
        raise RuntimeError("Student weight loading changed the fresh optimizer, iteration or teacher-loaded state")
