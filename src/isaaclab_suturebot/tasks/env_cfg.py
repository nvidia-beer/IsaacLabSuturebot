"""Native Isaac Lab configuration for state and stereo suturing policies."""

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCfg

from isaaclab_suturebot.physics import SutureSolverCfg


@configclass
class SutureEnvCfg(DirectRLEnvCfg):
    seed = 42
    decimation = 1
    episode_length_s = 5.0
    action_space = 6
    observation_space = 43
    state_space = 43
    stage: str = "approach"
    teacher_action_history: bool = True
    stereo: bool = False
    stereo_history: int = 2
    image_width: int = 192
    image_height: int = 144
    camera_source: str = "auto"
    camera_distance_scale: float = 0.65
    recording_frame: int = 4
    worker_substeps: int = 4
    reset_position_noise_m: float = 0.0007
    worker_log_dir: str = "outputs/workers"
    scaling_report: str = "outputs/scaling.json"
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=1,
        use_newton_actuators=False,
        physics=NewtonCfg(solver_cfg=SutureSolverCfg(), use_cuda_graph=False, num_substeps=1),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8, env_spacing=0.25, replicate_physics=True, clone_in_fabric=False
    )


@configclass
class SutureStereoEnvCfg(SutureEnvCfg):
    stereo = True
