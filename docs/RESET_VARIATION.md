# Translation-reset tests of the selected exit policies

The recommended **replay179 stereo checkpoint completed 8/8 exits at both
0.1 mm and 0.3 mm per-axis reset amplitudes**. Its canonical evaluation, image
ablations and video are also complete. The larger box therefore favors this
checkpoint over the earlier model50 in these particular eight tested directions.
Complete stereo needle extraction remains unverified.

The earlier selected `exit_stereo_guided192/model_50.pt` stereo policy succeeded
in all eight tested starts with 0.1 mm
per-axis variation and five of eight with 0.3 mm variation. Its state teacher
succeeded in two of eight at the larger setting. These are frozen-checkpoint
evaluations of one tissue pair and camera setup, with no retraining between
trials. They establish limited translation tolerance, not generalization to new
anatomy, cameras, orientations, or robot actuation.

Reset amplitude `a` independently samples `x,y` from `[-a,a]` and `z` from
`[0,a]`; orientation is unchanged. This is a rectangular box, **not a ball with
radius `a`**. The actual displacement norms were 0.0813–0.1488 mm for `a=0.1 mm`
and 0.2439–0.4464 mm for `a=0.3 mm` in the earlier trace-backed tests. Those
trials each had eight distinct measured initial poses.
The same seed 123 produces the same eight normalized draws at both amplitudes;
they are not sixteen independent directions. At 0.3 mm, the state teacher and
stereo student started at exactly matching actual poses.

| Selected policy | Per-axis amplitude | Successes | Other outcomes | Successful episode steps |
| --- | ---: | ---: | --- | --- |
| Recommended stereo replay179 | 0.1 mm | **8/8** | None | 194–198 |
| Recommended stereo replay179 | 0.3 mm | **8/8** | None | 191–207 |
| Replay179, fresh 0.3 mm trace | 0.3 mm | **8/8** | None | 191–207 |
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

## Replay179 continuation at both amplitudes

The recommended `exit_stereo_replay192_from50/model_interrupted.pt` checkpoint
also completed **8/8 exits** with per-axis amplitude 0.1 mm and seed 123, at
steps **194–198**, with no task failures or timeouts. Accepted entry errors were
**0.03743–0.10201 mm** and exit errors **0.03049–0.09359 mm**. The
[raw evaluation](validation/exit_stereo_replay179_reset01.json) records 63.717
seconds internally; the external wrapper took 68.527 seconds. This remains an
entry/exit test, not full stereo extraction.

At 0.3 mm the same checkpoint again completed **8/8**, at steps **191–207**,
with entry errors **0.01944–0.33457 mm** and exit errors **0.05577–0.22247 mm**.
The [larger-box evaluation](validation/exit_stereo_replay179_reset03.json) records
71.167 seconds internally and 76.044 seconds in the external wrapper. There
were no task failures or timeouts in either new reset test. The corresponding
earlier model50 and frozen state teacher completed 5/8 and 2/8 at 0.3 mm.

The [CPU matching audit](validation/exit_stereo_replay179_reset01_audit.json)
confirms identical physics identity, numerical camera, full environment
configuration and seed to the earlier model50 test at this amplitude. It also
matches the canonical replay179 run except for reset amplitude. The reset code
uses a per-world `SeedSequence([123, env_id])`: worker construction consumes the
first three-coordinate draw and initial environment reset consumes the second.
Reconstructed second draws agree with the **earlier measured** offsets within
3.45 nm of coordinate rounding. Their predicted displacement norms span
0.08131–0.14881 mm, consistent with the same rectangular-box semantics above.

Both newer reports store terminal snapshots but **no initial-pose trace**.
Matching new starting poses are therefore inferred from the unchanged reset
source and configuration, rather than independently measured in this run. The
[0.1 mm artifact manifest](validation/exit_stereo_replay179_reset01_artifacts.json)
and [0.3 mm audit and manifest](validation/exit_stereo_replay179_reset03_artifacts.json)
bind the raw reports, consoles, exact checkpoint and audit source. At 0.3 mm,
the source-derived draws agree with the earlier measured offsets within 2.89 nm;
the earlier student and teacher's actual measured offsets match exactly.
The [combined comparison](validation/replay179_reset_comparison.json) and
[hash manifest](validation/replay179_reset_comparison_artifacts.json) retain
this measured-versus-inferred distinction. The same eight normalized directions
are reused across amplitudes, and these tests do not establish broad
generalization. Replay179 also starts from model50 and changes the amount and
organization of training, so the comparison does not isolate replay's causal
effect. All historical model50 evidence is retained.

A subsequent **fresh 0.3 mm evaluation with a numerical trace** again passed
8/8, with episode lengths `[207, 192, 199, 200, 195, 200, 191, 195]`. Direct
array comparison now confirms that all eight full initial needle poses,
command poses, and 43-value state vectors are **bit-identical** to those in
the earlier model50 and state-teacher 0.3 mm traces. This strengthens the
comparison for the fresh run; it does not retrospectively measure the original
report-only trials. The [raw report](validation/exit_stereo_replay179_reset03_trace.json),
[508 KiB numerical trace](validation/exit_stereo_replay179_reset03_trace.npz),
[CPU audit](validation/exit_stereo_replay179_reset03_trace_audit.json) and
[manifest](validation/exit_stereo_replay179_reset03_trace_artifacts.json)
preserve the direct evidence.

The audit includes 1,579 first-episode transitions and excludes 77 samples
after a world's first episode ended; every excluded sample has zero executed
action. Accepted entry errors span 19.443–319.584 µm and exit errors
55.948–221.765 µm. Maximum measured off-arc position error is 0.44645 mm,
including the intentional initial translation, with 26.493 mrad maximum
orientation deviation and no backward arc increment exceeding 10 nm. Terminal
engaged track remains 5.182–5.530 mm, confirming this is entry/exit rather than
full needle clearance. The report records 72.076 seconds internally and
76.870 seconds in the wrapper.

Reproduce a student trial with a new output name:

```bash
scripts/with_mps.sh uv run --locked --extra isaaclab suturebot-evaluate \
  --controller student --stage exit --num-envs 8 --seed 123 \
  --checkpoint logs/exit_stereo_replay192_from50/model_interrupted.pt \
  --episode-seconds 12 --reset-position-noise 0.0001 \
  --output outputs/new_exit_stereo_noise_0001.json \
  --trace-output outputs/new_exit_stereo_noise_0001.npz
```

Use `0.0003` and another output name for the larger box. For the teacher
comparison, select `--controller teacher` and
`logs/exit_teacher_frozen32/model_final.pt`. A seed change alone does not change
the anatomy or camera; these tests do not certify a wider operating envelope.
