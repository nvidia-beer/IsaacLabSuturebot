"""Needle insertion with the dVRK tools on the phantom pad: drive the needle in at a target entry and out at a target
exit, across both walls of the wound.

Every environment is one world of the scene of ``fem_needle_grasp`` (FEM tissue, MuJoCo Warp tools and needle, and the
thread), stepped by the suture solver in 60 Hz frames. Each episode starts with the needle in the jaws and draws its
own stitch. The policy acts at 15 Hz, as SutureBot's GR00T policies: the needle driver's pose relative to its commanded
pose, and its jaw.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics import NewtonCfg

from isaaclab_suturebot.physics_cfg import FRAME_DT, SutureSolverCfg
from isaaclab_suturebot.tasks.needle_insertion import mdp


@configclass
class ActionsCfg:
    tools = mdp.ToolActionCfg()


@configclass
class PolicyStateGroupCfg(ObsGroup):
    """Tool, needle, target entry and exit, the stitch's state and the previous action: 78 values."""

    tool = ObsTerm(func=mdp.tool_state)
    needle = ObsTerm(func=mdp.needle_state)
    goals = ObsTerm(func=mdp.stitch_goals)
    stitch = ObsTerm(func=mdp.stitch_state)
    previous_action = ObsTerm(func=mdp.last_action)


@configclass
class CriticStateGroupCfg(PolicyStateGroupCfg):
    """The policy's observation with the jaw forces on the needle and whether the last target was out of reach."""

    jaw_forces = ObsTerm(func=mdp.jaw_forces)
    target_limited = ObsTerm(func=mdp.target_limited)


@configclass
class ObservationsCfg:
    policy: PolicyStateGroupCfg = PolicyStateGroupCfg()
    critic: CriticStateGroupCfg = CriticStateGroupCfg()


@configclass
class EventsCfg:
    """The suture worlds, and each episode's start with a new stitch."""

    suture_worlds = EventTerm(func=mdp.add_suture_worlds, mode="prestartup")
    start_stitch = EventTerm(func=mdp.start_stitch, mode="reset")


@configclass
class CurriculumCfg:
    """Stitches spread further from the scene's as the policy succeeds."""

    stitch_spread = CurrTerm(func=mdp.stitch_spread, params={"window": 64, "rate": 0.7, "step": 0.1, "start": 0.0})


@configclass
class RewardsCfg:
    """The tip's approach to its target, the insertion and exit errors, success, and light regularization."""

    target_progress = RewTerm(func=mdp.target_progress, weight=1.0)
    accuracy = RewTerm(func=mdp.accuracy, weight=20.0)
    success = RewTerm(func=mdp.success, weight=100.0)
    needle_lost = RewTerm(
        func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": ["needle_dropped", "suture_stopped"]}
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)


@configclass
class TerminationsCfg:
    success = DoneTerm(func=mdp.stitch_done)
    needle_dropped = DoneTerm(func=mdp.needle_dropped)
    suture_stopped = DoneTerm(func=mdp.suture_stopped)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class DVRKNeedleInsertionEnvCfg(ManagerBasedRLEnvCfg):
    """State task: random stitches whose spread grows with success."""

    # No Isaac Lab assets: the Newton manager puts a suture world at each environment's origin. Isaac Lab allows the
    # prestartup event that adds the worlds only with replicate_physics off.
    # env_spacing keeps the worlds close: the solver's coupling needs fewer trials when its coordinates are small.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=16, env_spacing=0.45, replicate_physics=False)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        # A step of the policy is four frames of the suture solver: 15 Hz, as the paper's GR00T policies act.
        self.decimation = 4
        self.episode_length_s = 15.0
        self.sim.dt = FRAME_DT
        self.sim.render_interval = self.decimation
        # The solver runs on the host between kernels: no CUDA graph of its frame.
        self.sim.physics = NewtonCfg(solver_cfg=SutureSolverCfg(), use_cuda_graph=False)

    def play_mode(self):
        """Play and evaluate stitches of the full spread."""
        super().play_mode()
        self.scene.num_envs = min(self.scene.num_envs, 4)
        self.curriculum.stitch_spread.params["start"] = 1.0
