"""Periodic checkpoint metadata must survive later training runs unchanged."""

import pytest

from isaaclab_suturebot.train import prepare_output_directory


@pytest.mark.parametrize("artifact", ["run.json", "model_25.pt"])
def test_existing_training_artifacts_are_preserved(tmp_path, artifact):
    run = tmp_path / "old_run"
    run.mkdir()
    contents = b"original task identity and weights"
    (run / artifact).write_bytes(contents)
    with pytest.raises(ValueError, match="new --output directory"):
        prepare_output_directory(run)
    assert (run / artifact).read_bytes() == contents


def test_fresh_output_can_be_created_beside_checkpoint(tmp_path):
    previous = tmp_path / "previous"
    previous.mkdir()
    (previous / "run.json").write_text('{"stage": "approach"}')
    destination = prepare_output_directory(tmp_path / "next_stage")
    assert destination.is_dir()
    assert (previous / "run.json").read_text() == '{"stage": "approach"}'
