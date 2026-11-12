"""Offline PPO trace analysis must retain unambiguous initializer provenance."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/analyze_feedback_trace.py"
SPEC = importlib.util.spec_from_file_location("analyze_feedback_trace", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
resolve_dataset_lineage = MODULE.resolve_dataset_lineage


def test_direct_bc_and_nested_ppo_provenance_resolve_the_same_dataset():
    bc = {"dataset_sha256": "a" * 64}
    ppo = {"source_checkpoint_metadata": {"source_checkpoint_metadata": bc}}
    assert resolve_dataset_lineage(bc) == {
        "sha256": "a" * 64,
        "metadata_paths": [["checkpoint_metadata"]],
    }
    assert resolve_dataset_lineage(ppo) == {
        "sha256": "a" * 64,
        "metadata_paths": [["checkpoint_metadata", "source_checkpoint_metadata", "source_checkpoint_metadata"]],
    }
    assert bc == {"dataset_sha256": "a" * 64}


def test_duplicate_identical_declarations_are_audited_at_every_ancestor():
    identity = resolve_dataset_lineage(
        {"dataset_sha256": "a" * 64, "source_checkpoint_metadata": {"dataset_sha256": "a" * 64}}
    )
    assert identity["sha256"] == "a" * 64
    assert len(identity["metadata_paths"]) == 2


def test_conflicting_deeper_identity_cannot_hide_behind_matching_current_metadata():
    with pytest.raises(ValueError, match="conflicting dataset"):
        resolve_dataset_lineage(
            {"dataset_sha256": "a" * 64, "source_checkpoint_metadata": {"dataset_sha256": "b" * 64}}
        )


@pytest.mark.parametrize("value", [None, 1, "", "not-a-digest", "a" * 63, "G" * 64])
def test_invalid_declared_hash_is_not_repaired_by_a_valid_parent(value):
    with pytest.raises(ValueError, match="invalid SHA-256"):
        resolve_dataset_lineage({"dataset_sha256": value, "source_checkpoint_metadata": {"dataset_sha256": "a" * 64}})


@pytest.mark.parametrize("metadata", [None, {}, {"source_checkpoint_metadata": {}}])
def test_missing_dataset_identity_is_rejected(metadata):
    with pytest.raises(ValueError, match="no recorded fitted-dataset"):
        resolve_dataset_lineage(metadata)


def test_malformed_or_cyclic_parent_is_rejected_even_after_a_valid_identity():
    for parent in ([], "unexpected", 42):
        with pytest.raises(ValueError, match="metadata dictionaries"):
            resolve_dataset_lineage({"dataset_sha256": "a" * 64, "source_checkpoint_metadata": parent})
    cyclic = {"dataset_sha256": "a" * 64}
    cyclic["source_checkpoint_metadata"] = cyclic
    with pytest.raises(ValueError, match="cycle"):
        resolve_dataset_lineage(cyclic)
