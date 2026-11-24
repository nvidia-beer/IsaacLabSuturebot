"""New contact-only needle task identity, independent state and legacy isolation."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab_suturebot.checkpoints import checkpoint_control_contract, configure_control, validate_checkpoint
from isaaclab_suturebot.control import GRASP_OBSERVATION_FIELDS, control_contract
from isaaclab_suturebot.curriculum import TaskProgress
from isaaclab_suturebot.evaluate import freeze_completed_actions
from isaaclab_suturebot.evaluation_trace import EvaluationTrace
from isaaclab_suturebot.observations import teacher_states
from isaaclab_suturebot.scaling import grasp_state_checks
from isaaclab_suturebot.terminal_evidence import terminal_snapshot


def snapshot(index=0):
    from test_curriculum import observation

    result = observation(index)
    result.update(reset_count=0, control_mode="physical_grasp")
    for key, shape in GRASP_OBSERVATION_FIELDS.items():
        result[key] = np.zeros(shape, dtype=float)
    for key in ("gripper_pose", "gripper_target_pose", "needle_relative_pose"):
        result[key][-1] = 1
    result["gripper_pose"][:3] = [0.002, 0.003, 0.004]
    result["gripper_target_pose"][:3] = [0.003, 0.004, 0.005]
    result["target_pose"] = result["gripper_target_pose"].copy()
    result["jaw_body_poses"][:, -1] = 1
    result["jaw_position_rad"] = np.array([0.2, 0.21])
    result["jaw_target_rad"] = np.array([0.3, 0.3])
    result["jaw_contact_normal_force_n"] = np.array([0.1, 0.2])
    result["jaw_contact_count"] = np.array([1, 2])
    # Intentionally nontrivial order: gripper, jaws, then independent needle.
    result["rigid_body_poses"] = np.stack([result["gripper_pose"], *result["jaw_body_poses"], result["needle_pose"]])
    result["rigid_body_velocities"] = np.zeros((4, 6))
    result["thread_positions"] = np.zeros((5, 3))
    result["thread_radius"] = 0.00015
    return result


def body_geometry():
    from test_curriculum import extraction_geometry

    geometry = extraction_geometry()
    geometry.update(
        control_mode="physical_grasp",
        rigid_body_labels=["palm", "jaw_left", "jaw_right", "needle"],
        rigid_body_rest_poses=snapshot()["rigid_body_poses"],
        needle_body_index=3,
        gripper_body_index=0,
        jaw_body_indices=[1, 2],
        tissue_triangles=geometry["reference_triangles"],
    )
    return geometry


def metadata(mode="physical_grasp"):
    return {
        "mode": "teacher",
        "stage": "approach",
        "solver_fingerprint": "source",
        "control_mode": mode,
        "control_contract": control_contract(mode),
        "environment_configuration": {"control_mode": mode},
    }


def test_fresh_defaults_grasp_and_missing_checkpoint_identity_restores_only_legacy():
    cfg = SimpleNamespace()
    configure_control(cfg)
    assert (cfg.control_mode, cfg.action_space, cfg.observation_space) == ("physical_grasp", 7, 72)
    configure_control(cfg, {"mode": "teacher"})
    assert (cfg.control_mode, cfg.action_space, cfg.observation_space) == ("free_needle", 6, 43)
    with pytest.raises(ValueError, match="differs"):
        configure_control(cfg, {"mode": "teacher"}, control_mode="physical_grasp")
    assert checkpoint_control_contract({"mode": "student"}) == control_contract("free_needle")
    with pytest.raises(ValueError, match="explicit"):
        checkpoint_control_contract({"control_mode": "physical_grasp"})


def test_contract_rejects_mode_layout_conflicts_and_cross_mode_stage_transfer(tmp_path):
    declared = metadata()
    declared["environment_configuration"]["control_mode"] = "free_needle"
    with pytest.raises(ValueError, match="conflicts"):
        checkpoint_control_contract(declared)
    declared = metadata()
    declared["control_contract"]["action_dimension"] = 6
    with pytest.raises(ValueError, match="incompatible"):
        checkpoint_control_contract(declared)
    path = tmp_path / "actor.pt"
    torch.save({"infos": metadata(), "actor_state_dict": {}}, path)
    with pytest.raises(ValueError, match="cross-mode"):
        validate_checkpoint(
            path,
            stage="exit",
            controller="teacher",
            solver_fingerprint="source",
            allow_stage_transfer=True,
            control_mode="free_needle",
        )
    assert (
        validate_checkpoint(
            path,
            stage="exit",
            controller="teacher",
            solver_fingerprint="source",
            allow_stage_transfer=True,
            control_mode="physical_grasp",
        )["control_mode"]
        == "physical_grasp"
    )


def test_72_features_separate_actual_needle_gripper_command_jaws_and_previous_seventh_action():
    task = TaskProgress(1, control_mode="physical_grasp")
    item = snapshot()
    actions = np.arange(7, dtype=np.float32)[None] / 10
    state = task.features([item], actions)
    proprio = task.proprioception([item], actions)
    assert state.shape == (1, 72) and proprio.shape == (1, 20)
    np.testing.assert_allclose(state[0, :3], item["needle_pose"][:3] / 0.01)
    np.testing.assert_allclose(state[0, 19:22], item["gripper_target_pose"][:3] / 0.01)
    np.testing.assert_allclose(state[0, 44:47], item["gripper_pose"][:3] / 0.01)
    np.testing.assert_allclose(state[0, 57:59], item["jaw_position_rad"])
    np.testing.assert_allclose(state[0, 61:63], item["jaw_target_rad"])
    np.testing.assert_allclose(state[0, 63:65], item["jaw_contact_normal_force_n"] / 0.1)
    np.testing.assert_array_equal(state[0, 30:37], actions[0])
    masked = teacher_states(state, action_history=False, control_mode="physical_grasp")
    np.testing.assert_array_equal(masked[0, 30:37], 0)
    np.testing.assert_array_equal(masked[0, 37:], state[0, 37:])
    np.testing.assert_array_equal(state[0, 30:37], actions[0])
    np.testing.assert_array_equal(proprio[0, 7:14], actions[0])
    np.testing.assert_allclose(proprio[0, 18:], item["jaw_target_rad"])
    changed = copy.deepcopy(item)
    changed["needle_pose"][0] += 0.5
    changed["jaw_position_rad"][:] = 99
    np.testing.assert_array_equal(task.proprioception([changed], actions), proprio)


@pytest.mark.parametrize(
    "counts,force,success",
    [([1, 1], [1e-4, 1e-4], True), ([0, 1], [1, 1], False), ([1, 1], [0, 1], False), ([1, 1], [1e-6, 1], False)],
)
def test_approach_needs_actual_bilateral_contact_not_only_ready_needle(counts, force, success):
    task = TaskProgress(1, control_mode="physical_grasp")
    item = snapshot()
    item["jaw_contact_count"] = np.array(counts)
    item["jaw_contact_normal_force_n"] = np.array(force)
    _, done, metrics = task.update([item], np.zeros((1, 7)))
    assert bool(metrics["success"][0]) is success
    assert bool(done[0]) is success
    assert not metrics["failure"][0]


def test_missing_or_nonfinite_grasp_state_fails_and_jaw_action_is_not_discarded():
    task = TaskProgress(2, stage="exit", control_mode="physical_grasp")
    items = [snapshot(0), snapshot(1)]
    items[1]["jaw_velocity_rad_s"][0] = np.nan
    actions = np.zeros((2, 7))
    actions[0, 6] = 0.7
    _, dones, metrics = task.update(items, actions)
    assert dones[1] and metrics["failure"][1]
    assert task.previous_action[0, 6] == pytest.approx(0.7)
    task.reset([1])
    assert task.previous_action[0, 6] == pytest.approx(0.7)
    np.testing.assert_array_equal(task.previous_action[1], 0)
    with pytest.raises(ValueError, match="7"):
        task.update(items, np.zeros((2, 6)))


def test_grasp_scaling_checks_actual_body_indices_thread_and_contact_values():
    items, geometry = [snapshot()], body_geometry()
    assert all(grasp_state_checks(items, geometry).values())
    items[0]["rigid_body_poses"][3, 0] += 0.1
    assert not grasp_state_checks(items, geometry)["independent_rigid_body_state"]
    items = [snapshot()]
    items[0]["thread_positions"][0, 0] = np.nan
    assert not grasp_state_checks(items, geometry)["grasp_state_contract"]
    items = [snapshot()]
    items[0]["jaw_contact_count"][0] = -1
    assert not grasp_state_checks(items, geometry)["grasp_state_contract"]


def test_seven_action_freeze_preserves_input_and_holds_incremental_jaws():
    actions = torch.ones(2, 7)
    frozen = freeze_completed_actions(actions, [None, {"success": True}])
    assert torch.equal(actions, torch.ones(2, 7))
    assert torch.equal(frozen[0], actions[0])
    assert torch.equal(frozen[1], torch.zeros(7))


def test_trace_and_terminal_evidence_preserve_independent_states_before_reset(tmp_path):
    trace = EvaluationTrace(1, control_mode="physical_grasp")
    item = snapshot()
    trace.before_step([item], np.zeros((1, 72)), np.zeros((1, 7)))
    terminal = terminal_snapshot(item, {}, 0)
    item["gripper_pose"][0] = 100
    item["jaw_target_rad"][:] = 1.3
    trace.after_step([0], [True], [False], {"success": [True]})
    output = tmp_path / "trace.npz"
    trace.save(output, {"controller": "zero", "checkpoint_metadata": None})
    with np.load(output, allow_pickle=False) as archive:
        assert json.loads(archive["metadata_json"].item())["control_contract"] == control_contract("physical_grasp")
        assert archive["executed_actions"].shape == (1, 1, 7)
        assert archive["gripper_pose"][0, 0, 0] == 0.002
        assert archive["rigid_body_poses"].shape == (1, 1, 4, 7)
        assert archive["thread_positions"].shape == (1, 1, 5, 3)
    assert terminal["terminal_state"]["gripper_pose"][0] == 0.002
    assert terminal["terminal_state"]["jaw_target_rad"] == [0.3, 0.3]
    assert terminal["terminal_state"]["command_target_body"] == "gripper"


def test_legacy_reference_controllers_refuse_physical_grasp_geometry():
    from isaaclab_suturebot.feedback_reference import FeedbackReferenceController
    from isaaclab_suturebot.reference import ReferenceController

    for controller in (ReferenceController, FeedbackReferenceController):
        with pytest.raises(ValueError, match="only free_needle"):
            controller({"control_mode": "physical_grasp"}, SimpleNamespace())


def test_native_mirror_copies_all_independent_bodies_in_explicit_order_and_selective_reset():
    import newton

    from isaaclab_suturebot.physics import SutureWorkerSolver, populate_worker_worlds

    geometry = body_geometry()
    builder = newton.ModelBuilder()
    populate_worker_worlds(builder, geometry, 2, control_mode="physical_grasp")
    model = builder.finalize(device="cpu")
    assert model.shape_count == 2  # original needle mesh once per world, no capsule overlay
    assert np.all(model.shape_type.numpy() == int(newton.GeoType.MESH))
    items = [snapshot(i) for i in range(2)]
    for item in items:
        item["tissue_positions"] = geometry["tissue_rest_positions"].copy()
    pool = SimpleNamespace(num_envs=2, config=SimpleNamespace(control_mode="physical_grasp"), observe=lambda: items)
    solver = SutureWorkerSolver(model, pool)
    state = model.state()
    items[1]["rigid_body_poses"][1, 0] += 0.123
    solver.synchronize_state(state)
    assert model.body_count == 8 and solver.actions.shape == (2, 7)
    np.testing.assert_allclose(state.body_q.numpy(), np.concatenate([item["rigid_body_poses"] for item in items]))
    np.testing.assert_allclose(state.joint_q.numpy().reshape(-1, 7), state.body_q.numpy())
    neighbor = state.body_q.numpy()[4:].copy()
    pool.reset = lambda ids: [snapshot(i) for i in ids]
    solver.actions[:] = 0.5
    solver.reset_worlds([0])
    solver.synchronize_state(state)
    np.testing.assert_array_equal(state.body_q.numpy()[4:], neighbor)
    np.testing.assert_array_equal(solver.actions[0], 0)
    np.testing.assert_array_equal(solver.actions[1], 0.5)


def test_surgical_v2_is_bound_to_grasp_and_legacy_surgical_v1_stays_legacy():
    from isaaclab_suturebot.checkpoints import render_appearance_contract

    actual = metadata()
    actual["mode"] = "student"
    actual["camera"] = {"render_appearance": {"mode": "surgical", "version": 2}}
    assert render_appearance_contract(actual) == {"mode": "surgical", "version": 2}
    actual["camera"]["render_appearance"]["version"] = 1
    with pytest.raises(ValueError, match="version"):
        render_appearance_contract(actual)
    legacy = {"mode": "student", "camera": {"render_appearance": {"mode": "surgical", "version": 1}}}
    assert render_appearance_contract(legacy)["version"] == 1
    legacy["camera"]["render_appearance"]["version"] = 2
    with pytest.raises(ValueError, match="version"):
        render_appearance_contract(legacy)


def test_real_rsl_models_use_seven_actions_and_stereo_student_cannot_read_grasp_state():
    from tensordict import TensorDict
    from test_agents import build_model

    from isaaclab_suturebot.tasks.agents import StatePPORunnerCfg, StereoDistillationRunnerCfg, runner_config

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        observations = TensorDict(
            {
                "policy": torch.zeros(2, 72),
                "critic": torch.zeros(2, 72),
                "teacher_state": torch.zeros(2, 72),
                "proprioception": torch.zeros(2, 20),
                "stereo_rgb": torch.rand(2, 12, 72, 96),
            },
            batch_size=[2],
        )
        teacher = build_model(runner_config(StatePPORunnerCfg()), "actor", observations, output_dim=7)
        student = build_model(runner_config(StereoDistillationRunnerCfg()), "student", observations, output_dim=7)
        with torch.no_grad():
            assert teacher(observations).shape == (2, 7)
            before = student(observations)
            poisoned = observations.clone()
            for name in ("policy", "critic", "teacher_state", "proprioception"):
                poisoned[name].fill_(float("nan"))
            torch.testing.assert_close(student(poisoned), before, rtol=0, atol=0)
            assert before.shape == (2, 7) and torch.isfinite(before).all()
    finally:
        torch.set_num_threads(threads)


def test_reference_guard_accepts_actual_dataclass_scene_config_for_legacy_only():
    from newton_solver_suturebot.parallel import SutureSceneConfig

    from isaaclab_suturebot.control import require_free_needle

    for control_mode in ("free_needle", "physical_grasp"):
        geometry = {"config": SutureSceneConfig(device="cpu", control_mode=control_mode), "control_mode": control_mode}
        if control_mode == "free_needle":
            require_free_needle(geometry, operation="test")
        else:
            with pytest.raises(ValueError, match="only free_needle"):
                require_free_needle(geometry, operation="test")


def test_grasp_gate_needs_extra_measured_checks_and_matching_control_contract(tmp_path, monkeypatch):
    from dataclasses import asdict

    from newton_solver_suturebot.parallel import SutureSceneConfig

    from isaaclab_suturebot.scaling import (
        GATE_SCHEMA_VERSION,
        GRASP_REQUIRED_CHECKS,
        REQUIRED_CHECKS,
        physical_configuration,
        validate_gate,
    )

    configuration = asdict(SutureSceneConfig(control_mode="physical_grasp", device="cpu"))
    runtime = {"physical_configuration": physical_configuration(configuration)}
    monkeypatch.setattr("isaaclab_suturebot.scaling.solver_fingerprint", lambda: "source")
    monkeypatch.setattr("isaaclab_suturebot.scaling.runtime_identity", lambda _: runtime)
    report = {
        "schema_version": GATE_SCHEMA_VERSION,
        "passed": True,
        "num_envs": 8,
        "checks": dict.fromkeys(REQUIRED_CHECKS, True),
        "solver_fingerprint": "source",
        "device": "cpu",
        "config": configuration,
        "runtime_identity": runtime,
        "control_contract": control_contract("physical_grasp"),
        "minimum_volume_ratios": [1.0] * 8,
        "measured_steps": 2,
        "warmup_steps": 1,
        "vertices_per_scene": 4,
        "tetrahedra_per_scene": 1,
        "measured_seconds": 1.0,
        "environment_steps_per_second": 16.0,
        "overlap_fraction": 1.0,
    }
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="separate-body"):
        validate_gate(path)
    report["checks"].update(dict.fromkeys(GRASP_REQUIRED_CHECKS, True))
    path.write_text(json.dumps(report))
    assert validate_gate(path, config=configuration)["passed"]
    report["control_contract"] = control_contract("free_needle")
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="control contract"):
        validate_gate(path)


def test_ready_contacting_needle_cannot_succeed_with_nonfinite_thread_or_secondary_body():
    for field, coordinate in (("thread_positions", (1, 0)), ("rigid_body_poses", (2, 0))):
        item = snapshot()
        item[field][coordinate] = np.nan
        _, done, metrics = TaskProgress(1, control_mode="physical_grasp").update([item], np.zeros((1, 7)))
        assert done[0] and metrics["failure"][0] and not metrics["success"][0]


@pytest.mark.parametrize("healthy", [False, True])
def test_scaling_persists_throughput_only_after_the_physical_gate_passes(tmp_path, monkeypatch, healthy):
    from isaaclab_suturebot.scaling import benchmark

    rest = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]], dtype=np.float32)

    class Pool:
        def __init__(self, config, num_envs, **kwargs):
            self.config = config
            self.items = []
            for index in range(num_envs):
                item = snapshot(index)
                item["pid"] = index + 100
                item["diagnostics"]["physical_time_s"] = 0.0
                item["tissue_positions"] = rest.copy()
                item["tissue_velocities"] = np.zeros_like(rest)
                self.items.append(item)
            self.initial = copy.deepcopy(self.items)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def observe(self):
            return copy.deepcopy(self.items)

        def geometry(self):
            return {
                "tissue_rest_positions": rest,
                "tissue_tetrahedra": np.array([[0, 1, 2, 3]]),
                "fixed_particle_indices": np.array([0]),
                "scope": "synthetic report test",
            }

        def step(self, actions):
            for index, item in enumerate(self.items):
                if healthy:
                    item["diagnostics"]["physical_time_s"] += self.config.frame_dt
                    item["needle_pose"][0] += actions[index, 0] * self.config.translation_step
                else:
                    item["diagnostics"]["failure_reason"] = "synthetic stopped physics"
                item["worker_started_ns"] = 0
                item["worker_finished_ns"] = 100
            return self.observe()

        def reset(self, ids):
            for index in ids:
                self.items[index] = copy.deepcopy(self.initial[index])
            return [copy.deepcopy(self.items[index]) for index in ids]

    monkeypatch.setattr("newton_solver_suturebot.parallel.ParallelSutureScenes", Pool)
    monkeypatch.setattr("isaaclab_suturebot.scaling.solver_fingerprint", lambda: "source")
    monkeypatch.setattr("isaaclab_suturebot.scaling.runtime_identity", lambda _: {})
    output = tmp_path / "gate.json"
    result = benchmark(num_envs=8, steps=2, warmup=1, device="cpu", output=output, control_mode="free_needle")
    saved = json.loads(output.read_text())
    assert saved == json.loads(json.dumps(result)) and result["passed"] is healthy
    assert result["measured_seconds"] > 0 and result["attempted_control_steps"] == 2
    for field in ("environment_steps_per_second", "vector_steps_per_second", "per_scene_realtime_factor"):
        if healthy:
            assert result[field] > 0
        else:
            assert result[field] is None
    assert result["throughput_status"] == ("healthy_gate_passed" if healthy else "withheld_physical_gate_failed")
