#!/usr/bin/env python3
"""Probe a selected stereo student's input isolation on CPU; no physics runs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

from isaaclab_suturebot.checkpoints import checkpoint_metadata


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe(checkpoint, *, seed=710):
    """Check the actual loaded model with two independently generated images."""
    checkpoint = Path(checkpoint)
    metadata = checkpoint_metadata(checkpoint)
    config = metadata["runner_configuration"]
    if metadata.get("mode") != "student" or config["obs_groups"]["student"] != ["stereo_rgb"]:
        raise ValueError("This diagnostic requires an explicitly image-only student checkpoint")
    camera = metadata["camera"]
    channels, height, width = 6 * camera["stereo_history"], camera["height"], camera["width"]
    # CPU construction and loading are explicit, regardless of the training device.
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    observations = TensorDict(
        {
            "policy": torch.zeros(2, 43),
            "critic": torch.zeros(2, 43),
            "teacher_state": torch.zeros(2, 43),
            "proprioception": torch.zeros(2, 17),
            "stereo_rgb": torch.randint(256, (2, channels, height, width), dtype=torch.uint8).float().div_(255),
        },
        batch_size=[2],
        device="cpu",
    )
    model_class, kwargs = resolve_class(copy.deepcopy(config["student"]))
    model = model_class(observations, config["obs_groups"], "student", 6, **kwargs).cpu().eval()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["student_state_dict"], strict=True)
    if sha256(checkpoint) != metadata["validated_checkpoint_sha256"]:
        raise ValueError("Checkpoint changed between metadata validation and model loading")
    with torch.inference_mode():
        baseline = model(observations)
        poisoned = observations.clone()
        for key in ("policy", "critic", "teacher_state", "proprioception"):
            poisoned[key].fill_(float("nan"))
        poisoned_actions = model(poisoned)
        image_only_actions = model(observations.select("stereo_rgb"))
        changed = observations.clone()
        changed["stereo_rgb"][0].zero_()
        changed_actions = model(changed)
        swapped_actions = model(observations[torch.tensor([1, 0])])
    checks = {
        "nonimage_poison_bitwise_unchanged": torch.equal(poisoned_actions, baseline),
        "image_only_dictionary_bitwise_unchanged": torch.equal(image_only_actions, baseline),
        "changing_world0_preserves_world1_exactly": torch.equal(changed_actions[1], baseline[1]),
        "world_permutation_equivariant": torch.equal(swapped_actions, baseline.flip(0)),
        "own_image_change_affects_action": not torch.equal(changed_actions[0], baseline[0]),
        "finite_outputs": bool(torch.isfinite(poisoned_actions).all()),
    }
    return {
        "schema_version": 1,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": metadata["validated_checkpoint_sha256"],
        "probe_script_sha256": sha256(__file__),
        "device": "cpu",
        "seed": seed,
        "input_shape": list(observations["stereo_rgb"].shape),
        "observation_groups": model.obs_groups,
        "image_groups": model.obs_groups_2d,
        **checks,
        "passed": all(checks.values()),
        "baseline_actions": baseline.tolist(),
        "world0_blank_image_actions": changed_actions[0].tolist(),
        "dependencies": {name: version(name) for name in ("torch", "rsl-rl-lib", "tensordict")},
        "scope": "CPU inference probes with synthetic uint8 images, not physical evaluation",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=710)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.output.resolve() in {args.checkpoint.resolve(), Path(__file__).resolve()}:
        parser.error("--output must not replace the checkpoint or probe script")
    report = probe(args.checkpoint, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"passed": report["passed"], "output": str(args.output), "checkpoint_sha256": report["checkpoint_sha256"]}
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
