# Stereo image provenance audit

The audited image path has no dynamic task-state, desired-action, or milestone
overlay. Tissue pixels follow the worker's accepted deformed vertices, and the
needle follows its accepted rigid pose. The image-only student's inference
selects RGB history without privileged vectors. This is an input-path audit,
not evidence of general stereo understanding or additional task successes.

The original [CPU probe report](validation/student_image_provenance_cpu.json)
records source hashes at revision `7086c22`. The locations below point into the
current sources; later formatting changed bytes without changing their ASTs:

| Evidence | Source location |
| --- | --- |
| Worker snapshots copy accepted `state_0.particle_q` and `state_0.body_q`; commanded `target_pose` is separate | [parallel.py, line 159](../third_party/newton-solver-suturebot/src/newton_solver_suturebot/parallel.py#L159) |
| A rejected coupling trial is retried; state buffers swap only after the coupler returns successfully | [example_fem_needle_insertion.py, line 556](../third_party/newton-solver-suturebot/src/newton_solver_suturebot/examples/example_fem_needle_insertion.py#L556) |
| The native Newton mirror copies worker positions/poses without another physical integration | [physics.py, line 27](../src/isaaclab_suturebot/physics.py#L27) |
| Rendering reads only `tissue_positions` and `needle_pose`, refits geometry, and renders both eyes from that state | [rendering.py, line 307](../src/isaaclab_suturebot/rendering.py#L307) |
| Surface/needle colors are constants; lighting and background are fixed | [rendering.py, line 23](../src/isaaclab_suturebot/rendering.py#L23), [line 282](../src/isaaclab_suturebot/rendering.py#L282), [line 328](../src/isaaclab_suturebot/rendering.py#L328) |
| Native policy images use current snapshots, not the interactive viewport or source videos | [env.py, line 195](../src/isaaclab_suturebot/tasks/env.py#L195) |
| History advances once per physical control step; selected resets repeat their new first image and preserve neighbors | [stereo_history.py, line 27](../src/isaaclab_suturebot/stereo_history.py#L27), [env.py, line 225](../src/isaaclab_suturebot/tasks/env.py#L225) |
| The default student selects only `stereo_rgb`; replay sampling keeps labels/provenance separate | [agents.py, line 134](../src/isaaclab_suturebot/tasks/agents.py#L134), [replay_distillation.py, line 266](../src/isaaclab_suturebot/replay_distillation.py#L266) |

Installed RSL-RL 5.5.1 `rsl_rl/runners/on_policy_runner.py:163` returns
`alg.get_policy()`, and `rsl_rl/algorithms/distillation.py:250` returns the raw
student. Teacher guidance therefore affects training controls only. The separate
[loaded-checkpoint input audit](STUDENT_INPUT_ISOLATION.md) verifies the earlier model50 student's
image-only selection and inference-batch isolation. Repeated initial frames can
identify an ordinary episode boundary; they do not carry milestone/status data.

There is a **static target-conditioned camera prior**. At initialization,
[rendering.py:250](../src/isaaclab_suturebot/rendering.py#L250) chooses framing
points within 18 mm of `insertion_plan.center` and includes the canonical
`ready_pose`. Camera poses then remain fixed. This is deliberate framing of the
selected single entry/exit workspace, but it supplies target-location knowledge
through camera placement. Arbitrary-goal claims would need independently fixed
cameras or explicit accounting for this prior. No task-stage input changes
materials, lights, camera poses, or pixels during a rollout.

The [standalone probe](../scripts/check_student_image_provenance.py) creates two
small synthetic worlds and uses the actual Newton CPU ray renderer. All nine
checks passed: poisoned unused privileged fields leave pixels bit-identical;
moving the needle or deforming tissue changes only that world's images;
renderer particle/body arrays exactly equal the supplied snapshot arrays; left
and right differ; and camera poses remain fixed. The fixture does not include
an insertion plan, so the static framing limitation above is a separate source
finding. No physics workers or learned policy run in this rendering probe.

```bash
WARP_CACHE_PATH=/tmp/suturebot-render-audit-cache \
  .venv/bin/python scripts/check_student_image_provenance.py \
  --output outputs/student_image_provenance_cpu.json
.venv/bin/pytest -q tests/test_agents.py tests/test_history.py tests/test_replay_distillation.py
```

The test command passed 42 tests and 13 subtests. The report records source and
dependency hashes. Archived script SHA256:
`c1919a828cf633e160dd877f5cca6428c81e8b19df49f6d2e27333084c5eb906`.
Archived report SHA256:
`133f7b68647b399a48427c110351be0fb68989ed8fee9625aeabc4cccbbcda11`.

The [original probe script](validation/check_student_image_provenance_7086c22_original.py.txt)
is preserved verbatim with the hash above. After the six-file formatting cleanup,
all nine checks passed again in a [separate CPU report](validation/student_image_provenance_cpu_formatted.json).
The [formatting and rerun record](validation/formatting_after_7086c22.json) binds
both script versions, identical ASTs and the exact CPU command. The original
report and its source hashes have not been rewritten.
