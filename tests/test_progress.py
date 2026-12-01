import math

import torch

from isaaclab_suturebot.tasks.needle_insertion.mdp.progress import PASSAGES, StitchProgress

NAN = [math.nan] * 3
TARGETS = torch.tensor([[[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]])


def _state(entry=NAN, exit_point=NAN, passages=0, held=True):
    return {
        "entry_position": torch.tensor([entry]),
        "exit_position": torch.tensor([exit_point]),
        "passages": torch.tensor([float(passages)]),
        "jaw_needle_contact_count": torch.tensor([[float(held)] * 2]),
        "jaw_contact_normal_force_n": torch.tensor([[0.1 * held] * 2]),
    }


def test_the_insertion_error_is_that_of_the_first_entry():
    progress = StitchProgress(1, "cpu")
    progress.update(_state(), TARGETS)
    assert not progress.entered.item() and progress.insertion_error_m.isnan().item()
    progress.update(_state(entry=[0.0, 0.002, 0.0]), TARGETS)
    assert progress.entered_now.item()
    assert math.isclose(progress.insertion_error_m.item(), 0.002, rel_tol=1e-6)
    # The targets move with the tissue; the error stays that of the step the tip entered.
    progress.update(_state(entry=[0.0, 0.002, 0.0]), TARGETS + 0.001)
    assert progress.entered.item() and not progress.entered_now.item()
    assert math.isclose(progress.insertion_error_m.item(), 0.002, rel_tol=1e-6)


def test_success_needs_both_walls_and_measures_the_exit():
    progress = StitchProgress(1, "cpu")
    entry = [0.0, 0.0, 0.0]
    progress.update(_state(entry, [0.005, 0.0, 0.0], passages=PASSAGES - 1), TARGETS)
    assert not progress.success.item() and progress.exit_error_m.isnan().item(), "out into the wound is one wall"
    progress.update(_state(entry, [0.01, 0.0, 0.001], passages=PASSAGES), TARGETS)
    assert progress.success_now.item()
    assert math.isclose(progress.exit_error_m.item(), 0.001, rel_tol=1e-6)
    progress.update(_state(entry, [0.01, 0.0, 0.001], passages=PASSAGES), TARGETS)
    assert progress.success.item() and not progress.success_now.item()


def test_a_needle_that_fell_through_both_walls_is_no_success():
    progress = StitchProgress(1, "cpu")
    progress.update(_state([0.0] * 3, [0.01, 0.0, 0.0], passages=PASSAGES, held=False), TARGETS)
    assert not progress.success.item() and progress.exit_error_m.isnan().item()


def test_two_bites_of_the_entry_side_are_no_success():
    progress = StitchProgress(1, "cpu")
    progress.update(_state([0.0] * 3, [0.004, 0.0, 0.0], passages=PASSAGES), TARGETS)
    assert not progress.success.item(), "the last exit is on the entry's side of the wound"


def test_partial_reset_does_not_touch_other_environments():
    progress = StitchProgress(3, "cpu")
    state = {name: value.expand(3, *value.shape[1:]) for name, value in _state([0.0] * 3, [0.01, 0, 0], 2).items()}
    progress.update(state, TARGETS.expand(3, 2, 3))
    progress.reset(torch.tensor([1]))
    assert progress.entered.tolist() == [True, False, True]
    assert progress.success.tolist() == [True, False, True]
    assert progress.success_now.tolist() == [True, False, True]
    assert progress.insertion_error_m.isnan().tolist() == [False, True, False]
    assert progress.exit_error_m.isnan().tolist() == [False, True, False]
