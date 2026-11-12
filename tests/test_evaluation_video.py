"""Policy pixels, first-episode holds, and atomic video encoding on CPU."""

from __future__ import annotations

import json
import shutil
import subprocess
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from isaaclab_suturebot.evaluate import ablate_stereo_observations, main
from isaaclab_suturebot.evaluation_video import EvaluationVideo, current_stereo_rgb, require_ffmpeg


def pixels(worlds=2):
    result = torch.zeros(worlds, 12, 12, 16)
    result[:, :6] = 1  # Previous pair must never appear in the current-view movie.
    result[:, 6] = 1  # Current left is red.
    result[:, 10] = 1  # Current right is green.
    return result


def outcome(step, kind="success"):
    return {"steps": step, "success": kind == "success", "failure": kind == "failure", "timeout": kind == "timeout"}


def recorder(path, **kwargs):
    return EvaluationVideo(
        path, num_envs=2, frame_dt=1 / 60, checkpoint="model_final.pt", stage="exit", ablation="none", **kwargs
    )


def test_current_pair_channel_order_and_display_quantization_do_not_mutate_policy():
    original = pixels()
    snapshot = original.clone()
    pair = current_stereo_rgb(original)
    assert pair.shape == (2, 2, 12, 16, 3)
    np.testing.assert_array_equal(pair[:, 0], np.broadcast_to([255, 0, 0], pair[:, 0].shape))
    np.testing.assert_array_equal(pair[:, 1], np.broadcast_to([0, 255, 0], pair[:, 1].shape))
    pair[:] = 0
    torch.testing.assert_close(original, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["none", "blank", "swap"])
def test_actual_post_ablation_pixels_are_the_capture_source(mode):
    original = TensorDict({"stereo_rgb": pixels(), "teacher_state": torch.full((2, 43), float("nan"))}, batch_size=[2])
    supplied = ablate_stereo_observations(original, mode)
    pair = current_stereo_rgb(supplied["stereo_rgb"])
    if mode == "blank":
        assert not pair.any()
    else:
        expected = [[255, 0, 0], [0, 255, 0]]
        if mode == "swap":
            expected.reverse()
        np.testing.assert_array_equal(pair[0, :, 0, 0], expected)
    assert torch.isnan(original["teacher_state"]).all()  # Recorder needs no privileged state.


@pytest.mark.parametrize(
    "value", [torch.zeros(2, 9, 2, 2), torch.full((2, 6, 2, 2), float("nan")), torch.full((2, 6, 2, 2), 1.01)]
)
def test_invalid_pixel_contract_is_rejected(value):
    with pytest.raises(ValueError):
        current_stereo_rgb(value)


def test_completed_world_holds_last_sample_without_resurrection_or_result_aliasing(tmp_path):
    video = recorder(tmp_path / "movie.mp4", ffmpeg="unused")
    frames = []
    with patch.object(video, "_write", side_effect=lambda frame: frames.append(frame.copy())):
        video.capture(pixels(), step=0, results=[None, None])
        completed = outcome(1)
        video.capture(torch.ones_like(pixels()), step=1, results=[completed, None])
        completed["success"] = False
        video.capture(torch.zeros_like(pixels()), step=2, results=[None, None])
        assert len(frames) == 2  # Exactly steps 0 and 2; odd steps aren't sampled.
        np.testing.assert_array_equal(video.panes[0], current_stereo_rgb(pixels())[0])
        assert not video.panes[1].any()
        assert video.outcomes[0]["success"] is True
        assert video.pane_steps == [0, 2]
        with patch("PIL.ImageDraw.ImageDraw.text") as caption:
            video._grid()
            labels = [call.args[1] for call in caption.call_args_list]
        assert any("HELD SUCCESS | terminal step 1" in label for label in labels)
        assert any("NOT exact terminal states" in label for label in labels)
    video.abort()


def test_nonzero_initial_capture_and_earlier_steps_cannot_replace_first_episode(tmp_path):
    video = recorder(tmp_path / "movie.mp4", ffmpeg="unused")
    with pytest.raises(ValueError, match="step zero"):
        video.capture(pixels(), step=2, results=[None, None])
    with patch.object(video, "_write"):
        video.capture(pixels(), step=0, results=[None, None])
        with pytest.raises(ValueError, match="increase"):
            video.capture(pixels(), step=0, results=[None, None])
    video.abort()


def test_pipe_failure_reaps_encoder_and_preserves_existing_destination(tmp_path):
    destination = tmp_path / "movie.mp4"
    destination.write_bytes(b"previous complete video")
    process = Mock()
    process.stdin.write.side_effect = BrokenPipeError("encoder died")
    process.stdin.closed = False
    process.poll.return_value = None
    process.wait.return_value = -9
    video = recorder(destination, ffmpeg="unused")
    with patch("isaaclab_suturebot.evaluation_video.subprocess.Popen", return_value=process):
        with pytest.raises(BrokenPipeError):
            video.capture(pixels(), step=0, results=[None, None])
    process.kill.assert_called_once()
    process.wait.assert_called_once()
    assert video._log.closed
    assert list(tmp_path.iterdir()) == [destination]
    assert destination.read_bytes() == b"previous complete video"
    video.abort()  # Repeated cleanup does not signal a reused process identifier.
    process.kill.assert_called_once()


def test_encoder_nonzero_exit_never_publishes_partial_video(tmp_path):
    process = Mock()
    process.stdin.closed = True
    process.poll.return_value = 1
    process.wait.return_value = 1
    video = recorder(tmp_path / "movie.mp4", ffmpeg="unused")
    with patch("isaaclab_suturebot.evaluation_video.subprocess.Popen", return_value=process):
        video.capture(pixels(), step=0, results=[None, None])
        with pytest.raises(RuntimeError, match="ffmpeg failed"):
            video.finish([outcome(1), outcome(1, "failure")])
    assert not list(tmp_path.iterdir())
    assert video._log.closed


def test_encoder_start_exception_removes_private_files(tmp_path):
    video = recorder(tmp_path / "movie.mp4", ffmpeg="unused")
    with patch("isaaclab_suturebot.evaluation_video.subprocess.Popen", side_effect=OSError("launch failed")):
        with pytest.raises(OSError, match="launch failed"):
            video.capture(pixels(), step=0, results=[None, None])
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg unavailable")
def test_actual_short_mp4_encoding_and_first_episode_report(tmp_path):
    try:
        executable = require_ffmpeg()
    except RuntimeError as error:
        pytest.skip(str(error))
    path = tmp_path / "movie.mp4"
    video = recorder(path, ffmpeg=executable)
    try:
        video.capture(pixels(), step=0, results=[None, None])
        video.capture(torch.ones_like(pixels()), step=1, results=[outcome(1), None])
        video.capture(torch.zeros_like(pixels()), step=2, results=[outcome(1), None])
        report = video.finish([outcome(1), outcome(3, "timeout")])
    finally:
        video.abort()
    assert path.stat().st_size > 1000
    assert list(tmp_path.iterdir()) == [path]
    assert report["sampled_control_steps"] == [0, 2]
    assert report["last_sampled_input_step_per_world"] == [0, 2]
    assert report["frames"] == 62 and report["fps"] == 30
    assert report["first_episode_outcomes"] == [outcome(1), outcome(3, "timeout")]
    if probe := shutil.which("ffprobe"):
        result = subprocess.run(
            [
                probe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,avg_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        stream = json.loads(result.stdout)["streams"][0]
        assert int(stream["nb_frames"]) == report["frames"]
        assert stream["avg_frame_rate"] == "30/1"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg unavailable")
def test_actual_interrupted_video_retains_unknown_outcome_and_incomplete_slate(tmp_path):
    try:
        executable = require_ffmpeg()
    except RuntimeError as error:
        pytest.skip(str(error))
    path = tmp_path / "partial.mp4"
    video = recorder(path, ffmpeg=executable)
    try:
        video.capture(pixels(), step=0, results=[None, None])
        report = video.finish([outcome(1), None], interrupted=True)
        with patch("PIL.ImageDraw.ImageDraw.text") as caption:
            video._slate()
        labels = [call.args[1] for call in caption.call_args_list]
    finally:
        video.abort()
    assert any("INTERRUPTED" in label for label in labels)
    assert any("World 1: INCOMPLETE | not completed" in label for label in labels)
    assert report["evaluation_interrupted"] is True
    assert report["incomplete_worlds"] == [1]
    assert report["first_episode_outcomes"] == [outcome(1), None]
    assert report["frames"] == 61 and report["sampled_control_steps"] == [0]
    assert path.stat().st_size > 1000 and list(tmp_path.iterdir()) == [path]
    assert video._process.poll() == 0 and video._log.closed and video._closed


@pytest.mark.parametrize("controller", ["teacher", "reference", "zero"])
def test_nonstudent_video_rejected_before_physics_launch(controller):
    with patch(
        "sys.argv", ["evaluate", "--controller", controller, "--checkpoint", "unused.pt", "--video", "movie.mp4"]
    ):
        with pytest.raises(SystemExit, match="requires --controller student"):
            main()


def test_missing_encoder_fails_before_gate_or_physics():
    with (
        patch("sys.argv", ["evaluate", "--controller", "student", "--checkpoint", "unused.pt", "--video", "movie.mp4"]),
        patch("isaaclab_suturebot.evaluation_video.shutil.which", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="requires ffmpeg"):
            main()


@pytest.mark.parametrize("flags", [["--video", "movie.png"], ["--video", "same.mp4", "--output", "same.mp4"]])
def test_bad_video_path_rejected_before_physics(flags):
    with patch("sys.argv", ["evaluate", "--controller", "student", "--checkpoint", "unused.pt", *flags]):
        with pytest.raises(SystemExit, match="separate .mp4"):
            main()
