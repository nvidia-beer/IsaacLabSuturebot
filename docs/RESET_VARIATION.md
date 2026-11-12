# Translation-reset tests of the selected exit policies

The selected stereo policy succeeded in all eight tested starts with 0.1 mm
per-axis variation and five of eight with 0.3 mm variation. Its state teacher
succeeded in two of eight at the larger setting. These are frozen-checkpoint
evaluations of one tissue pair and camera setup, with no retraining between
trials. They establish limited translation tolerance, not generalization to new
anatomy, cameras, orientations, or robot actuation.

Reset amplitude `a` independently samples `x,y` from `[-a,a]` and `z` from
`[0,a]`; orientation is unchanged. This is a rectangular box, **not a ball with
radius `a`**. The actual displacement norms were 0.0813–0.1488 mm for `a=0.1 mm`
and 0.2439–0.4464 mm for `a=0.3 mm`. Each trial had eight distinct initial poses.
The same seed 123 produces the same eight normalized draws at both amplitudes;
they are not sixteen independent directions. At 0.3 mm, the state teacher and
stereo student started at exactly matching actual poses.

| Selected policy | Per-axis amplitude | Successes | Other outcomes | Successful episode steps |
| --- | ---: | ---: | --- | --- |
| Stereo `model_50.pt` | 0.1 mm | **8/8** | None | 212–221 |
| Stereo `model_50.pt` | 0.3 mm | **5/8** | Three task failures at steps 403, 405, 413 | 209–234 |
| Frozen-normalization state teacher | 0.3 mm | **2/8** | Six timeouts at step 720, without a valid first entry | 210–213 |

The stereo student's three task failures occurred in worlds 1, 6, and 7. They
had valid first entries but no accepted target exit. The report exposes a
generic task-failure flag; it does not establish a solver-specific cause.
The teacher succeeded only in worlds 2 and 3. Its remaining episodes exhausted
the 12-second horizon. This teacher is therefore not a validated recovery
supervisor across the larger reset box; extending distillation to those starts
requires a more reliable teacher first.

| Trial | Entry event error (mm) | Exit event error (mm) |
| --- | ---: | ---: |
| Stereo, 0.1 mm | 0.1192–0.2160, all eight | 0.4127–0.8271, all eight |
| Stereo, 0.3 mm | 0.1867–0.3582, all eight | 0.3217–0.7287, five successes only |
| State teacher, 0.3 mm | 0.03671–0.06275, two successes only | 0.02463–0.03253, two successes only |

Event errors use the task's 1 mm tolerance and simulated material targets. The
smaller errors among the teacher's two successful episodes do not erase its
six timeouts. Missing entry or exit errors are excluded from numerical ranges
and retain their explicit episode counts; they are not treated as zero.

The [comparison manifest](validation/reset_variation_comparison.json) verifies
matching physical configuration, assets, dependencies, seed and horizon, plus
the actual reset offsets. It binds the reports, numerical traces and exact CPU
audit script. The raw reports and per-world audits are:

- Stereo, 0.1 mm: [evaluation](validation/exit_stereo_50_noise_0.0001.json),
  [actual offsets and trace checks](validation/exit_stereo_50_noise_0.0001_audit.json).
- Stereo, 0.3 mm: [evaluation](validation/exit_stereo_50_noise_0.0003.json),
  [actual offsets and trace checks](validation/exit_stereo_50_noise_0.0003_audit.json).
- State teacher, 0.3 mm: [evaluation](validation/exit_teacher_frozen32_noise_0003.json),
  [actual offsets and trace checks](validation/exit_teacher_frozen32_noise_0003_audit.json).

The audits retain 1,720, 2,306 and 4,743 first-episode transitions respectively.
The corresponding 48, 998 and 1,017 world-frame samples after an earlier
episode's reset are excluded. Every included sample has the original reset
count, contiguous first-episode timing, and a terminal outcome matching its
evaluation. Recorded poses are pre-action; final physical terminal poses are
not included in these traces.

Reproduce a student trial with a new output name:

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
  --controller student --stage exit --num-envs 8 --seed 123 \
  --checkpoint logs/exit_stereo_guided192/model_50.pt \
  --episode-seconds 12 --reset-position-noise 0.0001 \
  --output outputs/new_exit_stereo_noise_0001.json \
  --trace-output outputs/new_exit_stereo_noise_0001.npz
```

Use `0.0003` and another output name for the larger box. For the teacher
comparison, select `--controller teacher` and
`logs/exit_teacher_frozen32/model_final.pt`. A seed change alone does not change
the anatomy or camera; these tests do not certify a wider operating envelope.
