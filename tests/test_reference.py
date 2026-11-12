"""The extraction reference includes the original planner's tail clearance."""

from types import SimpleNamespace

import numpy as np
from test_curriculum import extraction_geometry, extraction_observation

from isaaclab_suturebot.reference import ReferenceController, pose_at


def test_extract_reference_holds_the_tail_clearance_endpoint():
    geometry = extraction_geometry()
    config = SimpleNamespace(frame_dt=1 / 60, translation_step=0.0001, rotation_step=0.01)
    obs = extraction_observation()
    obs["diagnostics"]["physical_time_s"] = 30.0
    plan = geometry["insertion_plan"]
    endpoint = plan["finish_angle"] + geometry["needle_span"]
    obs["target_pose"] = pose_at(plan, endpoint)
    actions = ReferenceController(geometry, config, stage="extract")([obs])
    # Quaternion arithmetic uses float32; normalized action error is amplified
    # by the 0.01 radian action scale.
    np.testing.assert_allclose(actions, 0, atol=5e-6)
