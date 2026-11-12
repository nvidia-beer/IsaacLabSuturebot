"""Control-step and selected-reset behavior of stereo motion observations."""

import numpy as np
import pytest

from isaaclab_suturebot.stereo_history import StereoHistory


def pixels(values):
    image = np.zeros((len(values), 2, 4, 5, 3), dtype=np.uint8)
    image[:] = np.asarray(values, dtype=np.uint8)[:, None, None, None, None]
    return image


def test_advance_once_per_control_step_and_copy_source():
    history = StereoHistory(2)
    initial = pixels([10, 20])
    result = history.update(initial, step=0)
    np.testing.assert_array_equal(result[:, 0], initial)
    np.testing.assert_array_equal(result[:, 1], initial)
    initial.fill(99)
    assert result[0, 0, 0, 0, 0, 0] == 10
    current = pixels([11, 21])
    history.update(current, step=1)
    unchanged = history.update(pixels([55, 66]), step=1)
    np.testing.assert_array_equal(unchanged[:, 0], pixels([10, 20]))
    np.testing.assert_array_equal(unchanged[:, 1], current)
    next_frame = history.update(pixels([12, 22]), step=2)
    np.testing.assert_array_equal(next_frame[:, 0], current)
    np.testing.assert_array_equal(next_frame[:, 1], pixels([12, 22]))


@pytest.mark.parametrize("reset_after_observation", [False, True])
def test_selected_reset_repeats_new_frame_and_preserves_neighbors(reset_after_observation):
    history = StereoHistory(2)
    history.update(pixels([10, 20]), step=0)
    if reset_after_observation:
        history.update(pixels([11, 21]), step=1)
    history.reset([0])
    result = history.update(pixels([100, 21]), step=1)
    np.testing.assert_array_equal(result[0, 0], pixels([100])[0])
    np.testing.assert_array_equal(result[0, 1], pixels([100])[0])
    np.testing.assert_array_equal(result[1, 0], pixels([20])[0])
    np.testing.assert_array_equal(result[1, 1], pixels([21])[0])
    result = history.update(pixels([101, 22]), step=2)
    np.testing.assert_array_equal(result[:, 0], pixels([100, 21]))
    np.testing.assert_array_equal(result[:, 1], pixels([101, 22]))


def test_channel_order_is_old_left_rgb_old_right_rgb_new_left_rgb_new_right_rgb():
    history = StereoHistory(1)
    initial = np.zeros((1, 2, 4, 5, 3), dtype=np.uint8)
    initial[:] = np.arange(6).reshape(1, 2, 1, 1, 3)
    history.update(initial, step=0)
    result = history.update(initial + 6, step=1)
    channels = result.transpose(0, 1, 2, 5, 3, 4).reshape(1, 12, 4, 5)
    np.testing.assert_array_equal(channels[0, :, 0, 0], np.arange(12))


def test_single_frame_option_and_reject_invalid_history():
    history = StereoHistory(2, length=1)
    history.update(pixels([10, 20]), step=0)
    result = history.update(pixels([11, 21]), step=1)
    assert result.shape == (2, 1, 2, 4, 5, 3)
    np.testing.assert_array_equal(result[:, 0], pixels([11, 21]))
    with pytest.raises(ValueError, match="backwards"):
        history.update(pixels([10, 20]), step=0)
    with pytest.raises(ValueError, match="existing worlds"):
        history.reset([2])
    for length in (0, 3, True):
        with pytest.raises(ValueError, match="1 or 2"):
            StereoHistory(1, length=length)
