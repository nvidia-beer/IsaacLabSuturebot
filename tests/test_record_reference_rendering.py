"""Reference video sampling cannot skip the independent thread clock."""

import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from isaaclab_suturebot.visual_thread import VisualThread
from scripts import record_reference


def _scene():
    top = np.array([[-0.08, -0.06, 0], [0.08, -0.06, 0], [0.08, 0.06, 0], [-0.08, 0.06, 0]])
    geometry = {
        "tissue_rest_positions": top,
        "reference_positions": np.vstack((top, top - [0, 0, 0.005])),
        "reference_triangles": np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [1, 5, 6],
                [1, 6, 2],
                [2, 6, 7],
                [2, 7, 3],
                [3, 7, 4],
                [3, 4, 0],
            ]
        ),
        "needle_centerline": np.array([[0, 0, 0], [0.005, 0, 0.003], [0.008, 0, 0.003]]),
    }
    observation = {
        "needle_pose": np.array([0, 0, 0.004, 0, 0, 0, 1.0]),
        "tissue_positions": top.copy(),
        "reset_count": 0,
        "diagnostics": {"physical_time_s": 0.0, "status": "outside"},
    }
    return geometry, observation


@pytest.mark.parametrize("appearance", [None, "minimal"])
def test_recording_advances_every_snapshot_but_encodes_only_stride(monkeypatch, tmp_path, appearance):
    import newton_solver_suturebot.parallel as parallel

    from isaaclab_suturebot import curriculum, reference, rendering, scaling

    geometry, initial = _scene()
    created = []

    class Pool:
        def __init__(self, config, **_):
            self.config, self.index = config, 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def geometry(self):
            return geometry

        def observe(self):
            observation = copy.deepcopy(initial)
            observation["diagnostics"]["physical_time_s"] = self.index * self.config.frame_dt
            return [observation]

        def step(self, actions):
            assert actions.shape == (1, 6)
            self.index += 1
            return self.observe()

    class Renderer:
        def __init__(self, geometry, num_envs, *, appearance, width, height, **_):
            self.appearance, self.width, self.height = appearance, width, height
            self.thread = VisualThread(geometry, num_envs, "cpu") if appearance == "surgical" else None
            self.camera = SimpleNamespace(metadata=lambda: {"provenance": "CPU test camera"})
            self.advanced, self.rendered = [], []
            created.append(self)

        def advance_visuals(self, snapshots):
            self.advanced.append(snapshots[0]["diagnostics"]["physical_time_s"])
            if self.thread:
                self.thread.update(snapshots)

        def render(self, snapshots):
            self.rendered.append(snapshots[0]["diagnostics"]["physical_time_s"])
            if self.thread:
                self.thread.update(snapshots)
            return np.zeros((1, 2, self.height, self.width, 3), dtype=np.uint8)

        def appearance_metadata(self):
            return {"mode": self.appearance, "version": 1}

        def scene_metadata(self):
            return {"thread": None if self.thread is None else self.thread.metadata()}

        def diagnostics(self):
            return {"visual_thread": [] if self.thread is None else self.thread.diagnostics()}

    class Encoder:
        def __init__(self, argv, **_):
            self.stdin = io.BytesIO()
            Path(argv[-1]).write_bytes(b"test encoder placeholder")

        def wait(self, **_):
            return 0

        def kill(self):
            pytest.fail("Successful recording must not kill its encoder")

    monkeypatch.setattr(parallel, "ParallelSutureScenes", Pool)
    monkeypatch.setattr(rendering, "StereoRenderer", Renderer)
    monkeypatch.setattr(scaling, "validate_gate", lambda *_, **__: {"solver_fingerprint": "test fingerprint"})
    monkeypatch.setattr(reference, "ReferenceController", lambda *_: lambda _: np.zeros((1, 6)))
    metrics = {"success": np.zeros(1, bool), "failure": np.zeros(1, bool)}
    monkeypatch.setattr(
        curriculum, "TaskProgress", lambda *_, **__: SimpleNamespace(update=lambda *_: (None, None, metrics))
    )
    # Replace only this script's module references; Warp/platform may need
    # real subprocess and executable discovery during first initialization.
    monkeypatch.setattr(record_reference, "shutil", SimpleNamespace(which=lambda _: "test-ffmpeg"))
    monkeypatch.setattr(record_reference, "subprocess", SimpleNamespace(Popen=Encoder, PIPE=-1))
    output = tmp_path / "reference.mp4"
    arguments = [
        "--device",
        "cpu",
        "--num-envs",
        "1",
        "--frames",
        "17",
        "--stride",
        "16",
        "--width",
        "32",
        "--height",
        "32",
        "--output",
        str(output),
    ]
    if appearance is not None:
        arguments += ["--render-appearance", appearance]
    record_reference.main(arguments)
    renderer = created[0]
    np.testing.assert_allclose(renderer.advanced, np.arange(1, 18) / 60)
    np.testing.assert_allclose(renderer.rendered, [0, 16 / 60, 17 / 60])
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["encoded_frames"] == 2
    assert report["physical_steps"] == 17
    assert report["render_appearance"]["mode"] == (appearance or "surgical")
    assert report["learned_policy"] is False
    if renderer.thread:
        assert report["renderer_diagnostics"]["visual_thread"][0]["visual_substeps"] == 68
        assert report["render_scene"]["thread"]["tissue_force_feedback"] is False
        assert report["render_scene"]["thread"]["eyelets"] is False
    else:
        assert report["render_scene"]["thread"] is None
