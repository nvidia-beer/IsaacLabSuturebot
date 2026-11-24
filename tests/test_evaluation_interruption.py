"""Partial evaluation artifacts use returned transitions, never pending outcomes."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from isaaclab_suturebot.evaluate import main
from isaaclab_suturebot.evaluation_trace import EvaluationTrace, file_sha256


def setup_run(monkeypatch, tmp_path, *, interrupt_at=1, video=None, setup_interrupt=False):
    """Replace physical/native boundaries only; use the real evaluator and NPZ writer."""
    observations = TensorDict(
        {"teacher_state": torch.zeros(2, 43), "stereo_rgb": torch.zeros(2, 12, 12, 16)}, batch_size=[2]
    )
    base = SimpleNamespace(
        max_episode_length=3,
        geometry={},
        pool=SimpleNamespace(config=SimpleNamespace(frame_dt=1 / 60)),
        snapshots=[
            {
                "env_id": index,
                "reset_count": 0,
                "needle_pose": np.array([index, 0, 0, 0, 0, 0, 1], dtype=float),
                "target_pose": np.array([index, 0, 0, 0, 0, 0, 1], dtype=float),
                "needle_velocity": np.zeros(6),
                "tip_position": np.zeros(3),
                "diagnostics": {"physical_time_s": 0.0},
            }
            for index in range(2)
        ],
        renderer=SimpleNamespace(
            camera=SimpleNamespace(metadata=lambda: {"width": 16, "height": 12}),
            appearance_metadata=lambda: {"mode": "minimal", "version": 1},
        ),
        close=Mock(),
        get_observations=Mock(side_effect=KeyboardInterrupt if setup_interrupt else None, return_value=observations),
    )
    base.unwrapped = base
    actions_seen = []

    def step(actions):
        step_index = len(actions_seen)
        actions_seen.append(actions.clone())
        if step_index == interrupt_at:
            # Some workers may already have advanced. No full vector result has
            # returned, so the evaluator must not fabricate this step's outcome.
            base.snapshots[1]["needle_pose"][0] = 999
            raise KeyboardInterrupt
        first = step_index == 0
        metrics = {
            "success": np.array([first, False]),
            "failure": np.zeros(2, dtype=bool),
            "first_entry_error_m": np.array([0.0001, np.nan]),
            "final_exit_error_m": np.array([0.0002, np.nan]),
        }
        extras = {
            "suturebot": metrics,
            "time_outs": torch.tensor([False, not first]),
            "suturebot_terminal": {
                0: {
                    "terminal_evidence": {"status": "outside", "engaged_length_m": 0.0},
                    "terminal_state": {"needle_pose_xyzw": [0, 0, 0.004, 0, 0, 0, 1]},
                }
            },
        }
        return observations, torch.ones(2), torch.tensor([first, not first]), extras

    base.step = Mock(side_effect=step)
    gate = {"device": "cpu", "solver_fingerprint": "fixture", "runtime_identity": {"fixture": True}}
    monkeypatch.setattr("isaaclab_suturebot.scaling.validate_gate", lambda *args, **kwargs: gate)
    monkeypatch.setattr("isaaclab.app.launch_simulation", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr("isaaclab_suturebot.tasks.env.SutureEnv", lambda cfg: base)
    monkeypatch.setattr("isaaclab_rl.rsl_rl.RslRlVecEnvWrapper", lambda env, **kwargs: env)
    monkeypatch.setattr("isaaclab_suturebot.reference.ReferenceController", Mock())
    output, archive = tmp_path / "evaluation.json", tmp_path / "trace.npz"
    flags = [
        "evaluate",
        "--control-mode",
        "free_needle",
        "--controller",
        "student" if video else "zero",
        "--num-envs",
        "2",
        "--device",
        "cpu",
        "--output",
        str(output),
        "--trace-output",
        str(archive),
    ]
    policy_buffer = torch.full((2, 6), 0.25)
    if video:
        checkpoint = tmp_path / "student.pt"
        checkpoint.write_bytes(b"mocked runner payload: the evaluator still verifies exact checkpoint bytes")
        metadata = {
            "mode": "student",
            "stage": "approach",
            "validated_checkpoint_sha256": file_sha256(checkpoint),
            "camera": {"width": 16, "height": 12, "stereo_history": 2},
        }
        monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_checkpoint", lambda *args, **kwargs: metadata)
        monkeypatch.setattr("isaaclab_suturebot.checkpoints.validate_student_camera", Mock())
        runner = SimpleNamespace(load=Mock(), get_inference_policy=Mock(return_value=lambda obs: policy_buffer))
        monkeypatch.setattr("rsl_rl.runners.DistillationRunner", Mock(return_value=runner))
        monkeypatch.setattr("isaaclab_suturebot.evaluation_video.require_ffmpeg", lambda: "unused")
        monkeypatch.setattr("isaaclab_suturebot.evaluation_video.EvaluationVideo", Mock(return_value=video))
        flags += ["--checkpoint", str(checkpoint), "--video", str(tmp_path / "movie.mp4")]
    monkeypatch.setattr("sys.argv", flags)
    return SimpleNamespace(base=base, output=output, archive=archive, actions=actions_seen, policy_buffer=policy_buffer)


def test_interrupt_midstep_saves_real_completed_prefix_and_unknown_world(monkeypatch, tmp_path, capsys):
    fixture = setup_run(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 130
    report = json.loads(fixture.output.read_text())
    assert report["episodes_completed"] == report["observed_successes"] == 1
    assert report["episodes_unknown"] == 1 and report["unknown_env_ids"] == [1]
    assert report["success_rate"] is None and report["completed_episode_success_fraction"] == 1
    assert report["evaluation_interrupted"] is True and report["evaluation_completed"] is False
    assert "KeyboardInterrupt" in report["interruption_reason"]
    assert report["control_steps_completed"] == report["trace"]["steps"] == 1
    assert report["discarded_pending_trace_step"] is True
    first, unknown = report["episodes"]
    assert unknown is None
    assert first["success"] is True and first["failure"] is first["timeout"] is False
    assert first["terminal_evidence"] == {"status": "outside", "engaged_length_m": 0.0}
    assert first["terminal_state"]["needle_pose_xyzw"][2] == 0.004
    with np.load(fixture.archive, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["steps"] == 1 and metadata["evaluation"]["episodes"] == report["episodes"]
        np.testing.assert_array_equal(archive["dones"], [[True, False]])
        np.testing.assert_array_equal(archive["first_episode_mask"], [[True, True]])
        assert archive["needle_pose"].shape == (1, 2, 7)
        assert archive["needle_pose"][0, 1, 0] == 1  # Not worker's partially advanced 999 pose.
    final_print = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert final_print["success_rate"] is None and final_print["episodes_unknown"] == 1
    fixture.base.close.assert_called_once()


def test_interrupt_before_first_return_saves_zero_step_metadata_only(monkeypatch, tmp_path):
    fixture = setup_run(monkeypatch, tmp_path, interrupt_at=0)
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 130
    report = json.loads(fixture.output.read_text())
    assert report["episodes"] == [None, None]
    assert report["episodes_completed"] == report["observed_successes"] == report["control_steps_completed"] == 0
    assert report["success_rate"] is report["completed_episode_success_fraction"] is None
    assert report["episodes_unknown"] == 2
    with np.load(fixture.archive, allow_pickle=False) as archive:
        assert archive.files == ["metadata_json"]
        assert json.loads(archive["metadata_json"].item())["steps"] == 0
    fixture.base.close.assert_called_once()


def test_normal_completion_preserves_terminal_flags_and_full_trace(monkeypatch, tmp_path):
    fixture = setup_run(monkeypatch, tmp_path, interrupt_at=None)
    main()
    report = json.loads(fixture.output.read_text())
    assert report["success_rate"] == 0.5
    assert report["episodes_completed"] == report["control_steps_completed"] == report["trace"]["steps"] == 2
    assert report["episodes_unknown"] == 0 and report["unknown_env_ids"] == []
    assert report["evaluation_completed"] is True and report["evaluation_interrupted"] is False
    assert report["interruption_reason"] is None and report["discarded_pending_trace_step"] is False
    assert report["episodes"][0]["success"] is True
    assert report["episodes"][1]["timeout"] is True and report["episodes"][1]["success"] is False
    with np.load(fixture.archive, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["first_episode_mask"], [[True, True], [False, True]])
    fixture.base.close.assert_called_once()


@pytest.mark.parametrize("video_failure", [False, True])
def test_interrupted_video_finalization_keeps_numerical_evidence_and_closes(monkeypatch, tmp_path, video_failure):
    video = SimpleNamespace(
        capture=Mock(),
        abort=Mock(),
        finish=Mock(
            side_effect=RuntimeError("encoder unavailable") if video_failure else None,
            return_value={"evaluation_interrupted": True, "incomplete_worlds": [1]},
        ),
    )
    fixture = setup_run(monkeypatch, tmp_path, video=video)
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 130
    report = json.loads(fixture.output.read_text())
    video.finish.assert_called_once_with(report["episodes"], interrupted=True)
    video.abort.assert_called_once()
    fixture.base.close.assert_called_once()
    assert report["trace"]["steps"] == 1 and report["episodes"][1] is None
    if video_failure:
        assert report["video"]["published"] is False and "encoder unavailable" in report["video"]["reason"]
    else:
        assert report["video"]["incomplete_worlds"] == [1]
    torch.testing.assert_close(fixture.policy_buffer, torch.full((2, 6), 0.25), rtol=0, atol=0)
    torch.testing.assert_close(fixture.actions[1], torch.tensor([[0.0] * 6, [0.25] * 6]), rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["setup_interrupt", "step_error"])
def test_setup_interrupt_and_noninterrupt_errors_still_raise_without_partial_claim(monkeypatch, tmp_path, failure):
    fixture = setup_run(monkeypatch, tmp_path, setup_interrupt=failure == "setup_interrupt")
    if failure == "step_error":
        fixture.base.step.side_effect = RuntimeError("physical worker failed")
    with pytest.raises(KeyboardInterrupt if failure == "setup_interrupt" else RuntimeError):
        main()
    assert not fixture.output.exists() and not fixture.archive.exists()
    fixture.base.close.assert_called_once()


def test_interrupt_after_trace_commit_rolls_back_to_completed_report_prefix(monkeypatch, tmp_path):
    fixture = setup_run(monkeypatch, tmp_path, interrupt_at=None)
    original = EvaluationTrace.after_step
    traces = []

    def interrupt_after_second_append(trace, *args):
        original(trace, *args)
        traces.append(trace)
        if len(trace.rows) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(EvaluationTrace, "after_step", interrupt_after_second_append)
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 130
    report = json.loads(fixture.output.read_text())
    assert report["control_steps_completed"] == report["trace"]["steps"] == 1
    assert report["discarded_uncommitted_trace_steps"] == 1
    assert report["discarded_pending_trace_step"] is False
    assert report["episodes"][0]["success"] is True and report["episodes"][1] is None
    np.testing.assert_array_equal(traces[-1].completed, [True, False])
    assert traces[-1].pending is None
    with np.load(fixture.archive, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["dones"], [[True, False]])
        assert json.loads(archive["metadata_json"].item())["evaluation"]["episodes"] == report["episodes"]


def test_interrupt_mid_terminal_results_removes_uncommitted_first_world(monkeypatch, tmp_path):
    fixture = setup_run(monkeypatch, tmp_path, interrupt_at=None)
    step = fixture.base.step.side_effect

    def both_terminal(actions):
        obs, rewards, _, extras = step(actions)
        extras["suturebot"]["success"][:] = True
        return obs, rewards, torch.ones(2, dtype=torch.bool), extras

    fixture.base.step.side_effect = both_terminal
    calls = []

    def interrupt_second_world(extras, index):
        calls.append(index)
        if index == 1:
            raise KeyboardInterrupt
        return {"terminal_evidence": {"status": "outside"}, "terminal_state": None}

    monkeypatch.setattr("isaaclab_suturebot.evaluate.terminal_outcome_fields", interrupt_second_world)
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 130 and calls == [0, 1]
    report = json.loads(fixture.output.read_text())
    assert report["episodes"] == [None, None] and report["episodes_completed"] == 0
    assert report["observed_successes"] == report["control_steps_completed"] == report["trace"]["steps"] == 0
    assert report["success_rate"] is None
    assert report["discarded_uncommitted_trace_steps"] == 1
    with np.load(fixture.archive, allow_pickle=False) as archive:
        assert archive.files == ["metadata_json"]
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["steps"] == 0 and metadata["evaluation"]["episodes"] == [None, None]


@pytest.mark.parametrize("close_error", [None, RuntimeError("cleanup failed"), KeyboardInterrupt()])
def test_interrupted_artifacts_exist_before_slow_or_failing_close(monkeypatch, tmp_path, close_error):
    import time

    fixture = setup_run(monkeypatch, tmp_path)
    snapshot = []

    def close():
        # Inspect the real JSON/NPZ before simulating slow native worker joins.
        report = json.loads(fixture.output.read_text())
        assert report["artifact_publication_timing"] == "before_environment_cleanup"
        assert "excludes subsequent" in report["wall_seconds_scope"]
        assert report["episodes_completed"] == 1 and report["episodes"][1] is None
        assert report["trace"]["sha256"] == file_sha256(fixture.archive)
        with np.load(fixture.archive, allow_pickle=False) as archive:
            assert json.loads(archive["metadata_json"].item())["steps"] == 1
        snapshot.append(fixture.output.read_bytes())
        time.sleep(0.02)
        if close_error is not None:
            raise close_error

    fixture.base.close.side_effect = close
    expected = type(close_error) if close_error is not None else SystemExit
    with pytest.raises(expected) as raised:
        main()
    if close_error is None:
        assert raised.value.code == 130
    assert fixture.output.read_bytes() == snapshot[0]
    fixture.base.close.assert_called_once()


def test_interrupted_numeric_artifacts_precede_video_finalization(monkeypatch, tmp_path):
    video = SimpleNamespace(capture=Mock(), abort=Mock(), finish=Mock())
    fixture = setup_run(monkeypatch, tmp_path, video=video)
    first_trace_hash = []

    def finish(results, *, interrupted):
        report = json.loads(fixture.output.read_text())
        assert interrupted is True and report["video"]["published"] is False
        assert "pending" in report["video"]["reason"]
        assert report["episodes"] == results
        first_trace_hash.append(file_sha256(fixture.archive))
        return {"evaluation_interrupted": True, "published": True, "incomplete_worlds": [1]}

    def close():
        report = json.loads(fixture.output.read_text())
        assert report["video"]["published"] is True
        assert report["trace"]["sha256"] == first_trace_hash[0] == file_sha256(fixture.archive)
        with np.load(fixture.archive, allow_pickle=False) as archive:
            embedded = json.loads(archive["metadata_json"].item())["evaluation"]
            assert embedded["video"]["published"] is False
            assert "first interrupted report" in embedded["trace_embedded_evaluation_snapshot"]

    video.finish.side_effect = finish
    fixture.base.close.side_effect = close
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 130
    video.finish.assert_called_once()


def test_interrupted_artifacts_survive_simulation_context_exit_error(monkeypatch, tmp_path):
    from contextlib import contextmanager

    fixture = setup_run(monkeypatch, tmp_path)

    @contextmanager
    def simulation(*args, **kwargs):
        yield
        assert fixture.output.is_file() and fixture.archive.is_file()
        raise RuntimeError("native simulation context cleanup failed")

    monkeypatch.setattr("isaaclab.app.launch_simulation", simulation)
    with pytest.raises(RuntimeError, match="context cleanup failed"):
        main()
    assert json.loads(fixture.output.read_text())["evaluation_interrupted"] is True
    fixture.base.close.assert_called_once()


def test_normal_completed_artifacts_still_follow_cleanup(monkeypatch, tmp_path):
    fixture = setup_run(monkeypatch, tmp_path, interrupt_at=None)

    def close():
        assert not fixture.output.exists() and not fixture.archive.exists()

    fixture.base.close.side_effect = close
    main()
    report = json.loads(fixture.output.read_text())
    assert report["artifact_publication_timing"] == "after_environment_cleanup"
    assert "environment/context cleanup through" in report["wall_seconds_scope"]
    assert report["evaluation_completed"] is True
