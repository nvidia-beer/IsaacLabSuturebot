"""Feedback-label invariance augmentation is separate from physical transitions."""

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from isaaclab_suturebot.augmentation import actor_velocity_dropout, validate_velocity_dropout


def observations(count=8):
    shared = torch.arange(count * 43, dtype=torch.float32).reshape(count, 43) + 1
    return TensorDict({"policy": shared, "critic": shared, "teacher_state": shared}, batch_size=[count])


def test_actor_only_dropout_preserves_shared_critic_storage_and_original_inputs():
    original = observations()
    saved = original.clone()
    critic = torch.nn.Linear(43, 1)
    before = critic(original["critic"])
    augmented = actor_velocity_dropout(original, 1.0, generator=torch.Generator().manual_seed(17))
    assert torch.count_nonzero(augmented["policy"][:, 7:13]) == 0
    for group in original.keys():
        torch.testing.assert_close(original[group], saved[group], rtol=0, atol=0)
    torch.testing.assert_close(augmented["policy"][:, :7], saved["policy"][:, :7], rtol=0, atol=0)
    torch.testing.assert_close(augmented["policy"][:, 13:], saved["policy"][:, 13:], rtol=0, atol=0)
    assert augmented["policy"].data_ptr() != original["policy"].data_ptr()
    assert augmented["critic"].data_ptr() == original["critic"].data_ptr()
    torch.testing.assert_close(critic(augmented["critic"]), before, rtol=0, atol=0)
    torch.testing.assert_close(augmented["teacher_state"], saved["teacher_state"], rtol=0, atol=0)


def test_seeded_dropout_selects_whole_velocity_vectors_and_keeps_real_examples():
    original = observations(2048)
    first = actor_velocity_dropout(original, 0.25, generator=torch.Generator().manual_seed(42))
    second = actor_velocity_dropout(original, 0.25, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(first["policy"], second["policy"], rtol=0, atol=0)
    selected = (first["policy"][:, 7:13] == 0).all(dim=1)
    assert 350 < selected.sum() < 650
    torch.testing.assert_close(first["policy"][~selected], original["policy"][~selected], rtol=0, atol=0)
    assert not selected.all()


def test_disabled_augmentation_has_no_allocation_or_rng_effect():
    original = observations()
    generator = torch.Generator().manual_seed(42)
    before = generator.get_state().clone()
    assert actor_velocity_dropout(original, 0, generator=generator) is original
    torch.testing.assert_close(generator.get_state(), before, rtol=0, atol=0)


@pytest.mark.parametrize("probability", [-0.1, 1.1, np.nan, np.inf, True, "0.5"])
def test_invalid_dropout_probability_rejected(probability):
    with pytest.raises(ValueError, match="probability"):
        actor_velocity_dropout(observations(), probability)


def test_dataset_guard_accepts_only_feedback_schema2_for_enabled_augmentation():
    assert validate_velocity_dropout(0.5, {"schema_version": 2, "reference": "feedback"}) == 0.5
    for provenance in (
        {"schema_version": 1, "reference": "feedback"},
        {"schema_version": 2, "reference": "clock"},
        {},
    ):
        with pytest.raises(ValueError, match="schema 2 feedback"):
            validate_velocity_dropout(0.5, provenance)
        assert validate_velocity_dropout(0, provenance) == 0


def test_non43d_policy_group_is_rejected():
    wrong = TensorDict({"policy": torch.zeros(3, 17)}, batch_size=[3])
    with pytest.raises(ValueError, match="batch,43"):
        actor_velocity_dropout(wrong, 0.5)
