"""Native callback compatibility without creating a GL window or CUDA context."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from newton._src.viewer.image_logger import ImageLogger

from isaaclab_suturebot.play_visualizer import InspectionViewer, InspectionVisualizer


def test_inspection_preserves_actual_newton_image_logger_signature():
    viewer = object.__new__(InspectionViewer)
    logger = ImageLogger(device=None)
    viewer._image_logger = logger
    original_draw = logger.draw
    original_controls = logger.draw_controls

    viewer._patch_image_logger()

    assert logger.draw == original_draw
    assert logger.draw_controls == original_controls
    # This is the exact call that failed in the physical desktop smoke test.
    # With no selected image, Newton returns before accessing any GL resource.
    logger.draw(SimpleNamespace(imgui=object()), sidebar_width_px=320)


@pytest.mark.parametrize("failure", [False, True])
def test_native_viewer_failure_aborts_inspection_instead_of_saving_black_frame(failure, caplog):
    visualizer = object.__new__(InspectionVisualizer)
    visualizer._is_initialized = True
    visualizer._is_closed = False
    visualizer._runtime_headless = False
    visualizer._sim_time = 0.0
    visualizer._step_counter = 0
    visualizer._picking_enabled = False
    visualizer._viewer = SimpleNamespace(
        _update_frequency=1, is_paused=lambda: True, is_running=lambda: True
    )
    visualizer._pre_step = Mock()
    visualizer._pump_paused = Mock(side_effect=TypeError("broken draw callback") if failure else None)
    visualizer.backend = SimpleNamespace(model=SimpleNamespace(num_envs=1))

    if failure:
        with pytest.raises(RuntimeError, match="Interactive viewport failed"):
            visualizer.step(1 / 60)
        assert visualizer._viewer is None
        assert "broken draw callback" in caplog.text
    else:
        visualizer.step(1 / 60)
        assert visualizer._viewer is not None
    visualizer._pump_paused.assert_called_once()
