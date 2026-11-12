# Earlier model50 visual-policy input isolation

The earlier exit student, `logs/exit_stereo_guided192/model_50.pt`, passes a
CPU audit of its actual loaded model. Its checkpoint SHA-256 is
`5e18bdcee1cd6e03adfabfe326fc8c190079cbd3ac295915b5298978f9a7208f`.
The [reproducible report](validation/exit_stereo_guided192_50_input_isolation.json)
records the checkpoint and probe-script hashes, dependency versions, input shape,
random seed, model observation groups, and numerical output examples. The
[original probe result](validation/exit_stereo_guided192_50_input_isolation_initial_probe.json)
is retained separately; the standalone script reproduces all six checks.

The probe loads the checkpoint's recorded CNN configuration and student weights
strictly on CPU. It creates two independent synthetic `uint8` image stacks,
converts them with the environment's float32 `/255` rule, and evaluates the
deterministic model. The shape is `[2, 12, 144, 192]`: two worlds and two temporal
stereo RGB frames per observation.

| Check | Recorded result |
| --- | --- |
| Replace policy, critic, teacher-state, and command groups with NaNs | Actions remain bit-identical and finite |
| Remove every group except `stereo_rgb` | Actions remain bit-identical |
| Change world 0's image stack to zero | World 1's actions remain bit-identical |
| Exchange the two world observations | Actions exchange in the same order |
| Change the model's own image stack | Its actions change |

The loaded model reports no vector-observation groups and exactly one image
group, `stereo_rgb`. Neither the privileged state nor the optional command
observation is required by its forward pass. Teacher actions and replay labels
are not supplied to this probe.

Reproduce from the repository root:

```bash
.venv/bin/python scripts/check_student_input_isolation.py \
  --checkpoint logs/exit_stereo_guided192/model_50.pt \
  --output outputs/exit_stereo_guided192_50_input_isolation.json
```

The default seed is 710. The process uses CPU tensors and does not initialize
simulation workers or render images. It exits unsuccessfully if any check fails,
and rejects checkpoint configurations that are not explicitly image-only.

These checks establish input selection and inference-batch isolation for this
checkpoint and these probes. They do not establish physical world isolation,
successful suturing, robustness to unseen initial poses, or that both eyes are
individually necessary. Those questions require the separately recorded physics,
trajectory, and image-ablation evaluations. The synthetic input arrays contain
no rendered tissue or needle and are not additional physical success evidence.

The separate [stereo image provenance audit](STUDENT_IMAGE_PROVENANCE.md) traces
pixels back to accepted worker geometry and supplies a reproducible CPU
ray-rendering probe. It also documents the static target-conditioned camera
framing prior, which this model-input probe does not test.
