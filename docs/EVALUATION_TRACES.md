# Numerical evaluation traces

Add `--trace-output PATH.npz` to save the numerical inputs and outcomes of an
evaluation without storing images. For example, the initial reference-initialized
teacher can be diagnosed with:

```bash
scripts/with_mps.sh .venv/bin/python -m isaaclab_suturebot.evaluate \
  --controller teacher --stage exit \
  --checkpoint logs/reference_exit_bc/model_final.pt \
  --output outputs/reference_bc_evaluation.json \
  --trace-output outputs/reference_bc_evaluation.npz
```

Tracing is optional. It does not change policy observations, actions, physics or
success rules, and requests no additional rendering. A student still renders its
usual stereo input; those pixels are not stored. Evaluation clones action outputs
and sends zero actions for worlds whose first episode has already ended, preserving
the policy's own output buffer. All physical worlds continue to run until their
neighbors finish; completed worlds may have been automatically reset by Isaac Lab.

The JSON evaluation report includes the trace's absolute path and SHA-256. The
NPZ contains plain numeric arrays and a scalar `metadata_json` string, loadable
with `allow_pickle=False`. Its metadata embeds the full evaluation report before
the trace link is added, including actual environment/runner configuration,
runtime/gate identity, camera calibration and checkpoint metadata. Learned traces
require the validated SHA-256 of the exact checkpoint file, checked again after
loading. The archive also records each array's shape and dtype.

All arrays use `[control_step, world, ...]`; world index is the source worker's
`env_id`. The schema version is `1`, format
`isaaclab_suturebot.evaluation_trace`.

| Array | Meaning |
| --- | --- |
| `needle_pose`, `target_pose` | Pre-action measured needle pose and commanded servo pose; world XYZ metres followed by quaternion XYZW. |
| `needle_velocity`, `tip_position` | Pre-action source world linear/angular velocity and measured world tip position. |
| `teacher_state` | Actual 43-value environment observation, including any configured action-history masking. This diagnostic does not become a stereo student's input. |
| `executed_actions` | Six servo commands after clipping to `[-1,1]` and zeroing completed worlds; copied before environment reset can clear action buffers. |
| `physical_time_s`, `reset_count`, `env_ids` | Pre-action physical clock, reset count and source world identifiers. |
| `rewards`, `dones`, `timeouts` | Results of executing that row's action. |
| `task_*` | Post-step task metrics copied from preserved environment extras before reset, including accepted entry/exit errors and extraction clearance when applicable. NaN/infinity retain unavailable diagnostic values. |
| `first_episode_mask` | True through each world's first terminal transition, inclusive; false for all later automatically reset episodes. |

Do not treat the next row's pose as a terminal pose when `dones` is true: that
world may already have reset. Terminal outcome metrics are stored in the same row
as the command that produced them. Always use `first_episode_mask` for first-run
success, error or action analyses; later rows retain real values but are excluded
from the reported episode result.

```python
import json
import numpy as np

with np.load("outputs/reference_bc_evaluation.npz", allow_pickle=False) as trace:
    metadata = json.loads(trace["metadata_json"].item())
    active = trace["first_episode_mask"]
    first_terminal = active & trace["dones"]
    executed = trace["executed_actions"][active]
    terminal_entry_errors = trace["task_first_entry_error_m"][first_terminal]
```

The CPU tests verify copies across simulated auto-reset mutations, first-episode
masking, exact checkpoint identity in metadata, numeric archive loading, shape
contracts and completion-action freezing. These tests are not a physical policy
evaluation.
