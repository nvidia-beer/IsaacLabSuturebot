"""Check eight physical worlds through the native Isaac Lab environment lifecycle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from isaaclab_suturebot.tasks.env import SutureEnv
from isaaclab_suturebot.tasks.env_cfg import SutureStereoEnvCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", default="outputs/scaling.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/native_smoke"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = SutureStereoEnvCfg()
    cfg.scaling_report = args.gate
    cfg.episode_length_s = 0.1
    cfg.worker_log_dir = str(args.output / "workers")
    env = SutureEnv(cfg)
    try:
        observations, _ = env.reset()
        before = env.suture_solver.step_count
        timeout_seen = False
        for _ in range(8):
            observations, reward, terminal, time_out, extras = env.step(torch.zeros((8, 6), device=env.device))
            assert torch.isfinite(reward).all()
            assert not (terminal & time_out).any()
            timeout_seen |= bool(time_out.any())
            assert all(torch.isfinite(value).all() for value in extras["log"].values())
        assert env.suture_solver.step_count - before == 8
        assert observations["stereo_rgb"].shape == (8, 6 * cfg.stereo_history, cfg.image_height, cfg.image_width)
        assert observations["policy"].shape == (8, 43)
        assert observations["proprioception"].shape == (8, 17)
        pixels = env.stereo_images()
        eye_difference = float(np.abs(pixels[:, 0].astype(float) - pixels[:, 1]).mean())
        assert eye_difference > 0
        assert timeout_seen
        env.renderer.save_preview(env.snapshots, args.output / "stereo.png")
        report = {
            "num_envs": env.num_envs,
            "physical_steps": env.suture_solver.step_count - before,
            "manager": env.sim.physics_manager.__name__,
            "obs_shapes": {key: list(value.shape) for key, value in observations.items()},
            "time_limit_resets": timeout_seen,
            "mean_eye_difference": eye_difference,
            "camera": env.renderer.camera.metadata(),
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("NATIVE_SMOKE_RESULT", json.dumps(report))
    finally:
        env.close()


if __name__ == "__main__":
    main()
