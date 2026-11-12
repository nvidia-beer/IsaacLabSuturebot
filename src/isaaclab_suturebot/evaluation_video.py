"""Record the student's existing policy images without rendering or advancing physics."""

from __future__ import annotations

import copy
import hashlib
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def require_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("Student evaluation video requires ffmpeg on PATH")
    result = subprocess.run(
        [executable, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10, check=True
    )
    if "libx264" not in result.stdout:
        raise RuntimeError("Student evaluation video requires ffmpeg with the libx264 encoder")
    return executable


def current_stereo_rgb(pixels):
    """Copy newest normalized RGB eye pair from oldest-to-newest policy history."""
    if hasattr(pixels, "detach"):
        pixels = pixels.detach().cpu().numpy()
    pixels = np.asarray(pixels)
    if pixels.ndim != 4 or pixels.shape[1] < 6 or pixels.shape[1] % 6 or min(pixels.shape) <= 0:
        raise ValueError("Video requires [N,6*history,H,W] normalized stereo RGB")
    current = pixels[:, -6:]
    if not np.isfinite(current).all() or np.any(current < 0) or np.any(current > 1):
        raise ValueError("Video policy pixels must be finite in [0,1]")
    return np.rint(current.reshape(len(current), 2, 3, *current.shape[-2:]).transpose(0, 1, 3, 4, 2) * 255).astype(
        np.uint8
    )


def outcome_label(result):
    if result is None:
        return "INCOMPLETE"
    labels = [name.upper() for name in ("success", "failure", "timeout") if result[name]]
    return "+".join(labels) or "DONE"


class EvaluationVideo:
    """Keep first-episode panes; publish an MP4 only after encoding succeeds.

    Call ``capture`` before each action with the exact post-ablation policy
    observations and results already known before that action. Call ``finish``
    with final results, and ``abort`` in a finally block even if setup fails.
    """

    stride = 2

    def __init__(self, path, *, num_envs, frame_dt, checkpoint, stage, ablation, ffmpeg=None):
        self.path = Path(path)
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("Student video output must be an .mp4 file")
        if type(num_envs) is not int or num_envs < 1 or not np.isfinite(frame_dt) or frame_dt <= 0:
            raise ValueError("Video requires positive world count and control timestep")
        self.ffmpeg = require_ffmpeg() if ffmpeg is None else ffmpeg
        self.num_envs, self.frame_dt = num_envs, float(frame_dt)
        self.fps = 1 / self.frame_dt / self.stride
        self.checkpoint, self.stage, self.ablation = Path(checkpoint).name, stage, ablation
        self.outcomes = [None] * num_envs
        self.panes = None
        self.pane_steps = [None] * num_envs
        self.sampled_steps = []
        self.frames = 0
        self._last_call = -1
        self._temporary = self._process = self._log = None
        self._closed = False
        self._interrupted = False

    def _remember_outcomes(self, results):
        if len(results) != self.num_envs:
            raise ValueError("Video outcomes must contain one entry per world")
        for index, result in enumerate(results):
            if result is not None and self.outcomes[index] is None:
                if type(result.get("steps")) is not int or result["steps"] < 1:
                    raise ValueError("Completed video worlds need a positive terminal step")
                if any(type(result.get(key)) is not bool for key in ("success", "failure", "timeout")):
                    raise ValueError("Video outcomes require boolean success/failure/timeout")
                self.outcomes[index] = copy.deepcopy(result)

    def capture(self, policy_pixels, *, step, results):
        if self._closed:
            raise RuntimeError("Video is already closed")
        if type(step) is not int or step <= self._last_call:
            raise ValueError("Video control-step indices must increase from zero")
        if self._last_call < 0 and step != 0:
            raise ValueError("Video must begin before the first action, at control step zero")
        self._last_call = step
        self._remember_outcomes(results)
        if step % self.stride:
            return
        pairs = current_stereo_rgb(policy_pixels)
        if len(pairs) != self.num_envs:
            raise ValueError("Video image world count changed")
        if self.panes is None:
            if any(result is not None for result in self.outcomes):
                raise ValueError("First video capture cannot contain an already completed episode")
            self.panes = pairs.copy()
        elif pairs.shape != self.panes.shape:
            raise ValueError("Video image dimensions changed")
        for index, result in enumerate(self.outcomes):
            if result is None:
                self.panes[index] = pairs[index]
                self.pane_steps[index] = step
        self._write(self._grid())
        self.sampled_steps.append(step)

    def _canvas(self):
        _, _, height, width, _ = self.panes.shape
        columns = min(2, self.num_envs)
        size = (max(640, 2 * width * columns), max(240, 72 + (height + 48) * math.ceil(self.num_envs / columns)))
        return Image.new("RGB", tuple(value + value % 2 for value in size), (15, 18, 23))

    def _grid(self):
        canvas = self._canvas()
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), f"LEARNED STUDENT | {self.stage} | {self.checkpoint}", fill="white")
        draw.text(
            (8, 25),
            f"Current policy LEFT/RIGHT | ablation: {self.ablation} | sampled every 2 control steps",
            fill="white",
        )
        draw.text(
            (8, 44), "Completed panes held: sampled pre-action views, NOT exact terminal states", fill=(255, 215, 110)
        )
        _, _, height, width, _ = self.panes.shape
        for index, pair in enumerate(self.panes):
            x = index % min(2, self.num_envs) * 2 * width
            y = 72 + index // min(2, self.num_envs) * (height + 48)
            result = self.outcomes[index]
            status = "ACTIVE" if result is None else f"HELD {outcome_label(result)} | terminal step {result['steps']}"
            draw.text((x + 4, y), f"World {index}: {status}", fill="white")
            draw.text((x + 4, y + 15), f"Last sampled policy input step {self.pane_steps[index]}", fill="white")
            for eye, label in enumerate(("LEFT input", "RIGHT input")):
                draw.text((x + eye * width + 4, y + 30), label, fill="white")
                canvas.paste(Image.fromarray(pair[eye]), (x + eye * width, y + 48))
        return np.asarray(canvas)

    def _slate(self):
        canvas = self._canvas()
        draw = ImageDraw.Draw(canvas)
        lines = [
            f"{'INTERRUPTED | ' if self._interrupted else ''}FIRST-EPISODE RESULTS | {self.stage} | {self.checkpoint}",
            f"Learned student | stereo ablation: {self.ablation}",
            "Completed panes were held at their last sampled pre-action views.",
            "Those images are NOT exact terminal-state renders.",
            "",
        ]
        for index, result in enumerate(self.outcomes):
            terminal = "not completed" if result is None else f"terminal control step {result['steps']}"
            lines.append(f"World {index}: {outcome_label(result)} | {terminal}")
        for index, line in enumerate(lines):
            draw.text((12, 12 + 20 * index), line, fill="white")
        return np.asarray(canvas)

    def _start(self, frame):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(prefix="suture-student-video-", dir=self.path.parent)
        self._encoded = Path(self._temporary.name) / "video.mp4"
        self._log = (Path(self._temporary.name) / "ffmpeg.log").open("w+b")
        height, width = frame.shape[:2]
        self._process = subprocess.Popen(
            [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                f"{width}x{height}",
                "-r",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "fast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self._encoded),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._log,
        )

    def _write(self, frame):
        try:
            if self._process is None:
                self._start(frame)
            self._process.stdin.write(frame.tobytes())
            self.frames += 1
        except BaseException:
            self.abort()
            raise

    def finish(self, results, *, interrupted=False):
        if self._closed or not self.sampled_steps:
            raise RuntimeError("Cannot finalize an empty or closed video")
        try:
            self._interrupted = bool(interrupted)
            self._remember_outcomes(results)
            slate_frames = max(1, round(2 * self.fps))
            slate = self._slate()
            for _ in range(slate_frames):
                self._write(slate)
            self._process.stdin.close()
            if self._process.wait(timeout=30) != 0:
                self._log.seek(0)
                raise RuntimeError(f"ffmpeg failed: {self._log.read().decode(errors='replace')[-4000:]}")
            digest = hashlib.sha256(self._encoded.read_bytes()).hexdigest()
            self._encoded.replace(self.path)
            report = {
                "path": str(self.path.resolve()),
                "sha256": digest,
                "schema_version": 1,
                "frames": self.frames,
                "fps": self.fps,
                "sampled_frames": len(self.sampled_steps),
                "final_slate_frames": slate_frames,
                "sampled_control_steps": self.sampled_steps,
                "sampling_stride": self.stride,
                "control_timestep_s": self.frame_dt,
                "checkpoint_filename": self.checkpoint,
                "stage": self.stage,
                "stereo_ablation": self.ablation,
                "source": "actual post-ablation policy stereo_rgb, newest six channels, before action",
                "pane_order": "worlds row-major; current left RGB then current right RGB per world",
                "held_view_semantics": "completed worlds preserve last sampled pre-action view; not an exact terminal state; no auto-reset episode images",
                "last_sampled_input_step_per_world": self.pane_steps,
                "first_episode_outcomes": self.outcomes,
                "evaluation_interrupted": self._interrupted,
                "incomplete_worlds": [index for index, result in enumerate(self.outcomes) if result is None],
                "final_slate_seconds": slate_frames / self.fps,
            }
        except BaseException:
            self.abort()
            raise
        self.abort()
        return report

    def abort(self):
        """Idempotently reap the encoder and remove unpublished temporary files."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._process is not None:
                if self._process.poll() is None:
                    self._process.kill()
                self._process.wait(timeout=10)
                if self._process.stdin is not None and not self._process.stdin.closed:
                    try:
                        self._process.stdin.close()
                    except OSError:
                        pass
        finally:
            if self._log is not None:
                self._log.close()
            if self._temporary is not None:
                self._temporary.cleanup()
