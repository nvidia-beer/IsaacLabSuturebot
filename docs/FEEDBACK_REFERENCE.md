# Optional geometric feedback reference

`FeedbackReferenceController` supplies bounded Cartesian needle-servo commands
for the legacy `free_needle` task. It is a geometric controller with privileged
state, not a learned stereo policy or a controller for the physical gripper.
It rejects `physical_grasp` rather than inventing jaw actions.

The controller infers progress around a planned needle arc from the measured
needle orientation. Position error, orientation error, and command-to-measured
lag attenuate advancement. Large errors command recovery toward the arc before
advancing; a stalled needle does not accumulate unbounded phase. Commands use
finite servo increments and never overwrite the physical needle pose.

```python
from isaaclab_suturebot.feedback_reference import FeedbackReferenceController

controller = FeedbackReferenceController(geometry, config, stage="exit")
actions = controller(snapshots)  # float32 [num_envs, 6], clipped to [-1, 1]
diagnostics = controller.decision(snapshots[0])
```

To inspect this optional controller, generate a separate free-needle gate and
run an independent evaluation:

```bash
./docker/run.sh --mps scale --control-mode free_needle --output outputs/docker/scaling_free_needle.json
./docker/run.sh --mps -- python scripts/check_feedback_reference.py --reference feedback --stage exit --num-envs 8 --gate outputs/docker/scaling_free_needle.json --output outputs/docker/feedback_exit.json
```

Both commands use the same legacy physical workload. The script counts one
episode per scene, preserves accepted terminal measurements, and reports
successes, failures, and timeouts. A completed command only means the report was
written; inspect its outcomes before using any generated labels for learning.

Fixed arc geometry and servo thresholds do not solve arbitrary recovery,
moving material targets, large rotations, force limits, or tissue damage.
Test the resets and perturbations you intend to use. Reference reachability
does not establish that a learned policy will complete the task.
