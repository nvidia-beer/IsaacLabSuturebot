"""Episode-safe stereo frame history, indexed by physical control step."""

from __future__ import annotations

import numpy as np


class StereoHistory:
    """Store oldest-to-newest ``[world, history, eye, H, W, RGB]`` frames.

    Repeated observations of one control step never shift history. A selected
    reset repeats that world's new first image across history, even when the
    reset occurs at the same control-step index. Neighbor histories are kept.
    """

    def __init__(self, num_envs: int, length: int = 2):
        if type(length) is not int or length not in (1, 2):
            raise ValueError("Stereo history length must be 1 or 2")
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("Stereo history needs a positive world count")
        self.num_envs = num_envs
        self.length = length
        self._frames = None
        self._step = None
        self._pending_reset = np.ones(num_envs, dtype=bool)

    def reset(self, env_ids):
        indices = np.asarray(env_ids, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.num_envs):
            raise ValueError("Reset indices must identify existing worlds")
        self._pending_reset[indices] = True

    def update(self, pixels: np.ndarray, *, step: int) -> np.ndarray:
        pixels = np.asarray(pixels)
        if (
            pixels.ndim != 5
            or pixels.shape[:2] != (self.num_envs, 2)
            or pixels.shape[-1] != 3
            or pixels.dtype != np.uint8
        ):
            raise ValueError("Stereo history expects uint8 [world, eye=2, H, W, RGB=3] images")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 0:
            raise ValueError("Control-step index must be a nonnegative integer")
        if self._step is not None and step < self._step:
            raise ValueError("Control-step index cannot move backwards")
        if self._frames is None:
            self._frames = np.repeat(pixels[:, None], self.length, axis=1)
        elif pixels.shape != self._frames[:, 0].shape:
            raise ValueError("Stereo image dimensions changed within a run")
        elif step > self._step:
            self._frames[:, :-1] = self._frames[:, 1:]
            self._frames[:, -1] = pixels
        selected = self._pending_reset
        self._frames[selected] = pixels[selected, None]
        self._pending_reset.fill(False)
        self._step = int(step)
        return self._frames
