from types import SimpleNamespace

import torch

from isaaclab.managers import CurriculumTermCfg

from isaaclab_suturebot.tasks.needle_insertion.mdp.curriculum import stitch_spread
from isaaclab_suturebot.tasks.needle_insertion.mdp.progress import StitchProgress

PARAMS = {"window": 4, "rate": 0.75, "step": 0.25, "start": 0.0}


def _env(num_envs=4):
    env = SimpleNamespace(num_envs=num_envs, device="cpu", episode_length_buf=torch.ones(num_envs, dtype=torch.long))
    env._stitch_targets = SimpleNamespace(spread=None)
    env._stitch_progress = StitchProgress(num_envs, "cpu")
    return env


def _end(term, env, successes):
    env._stitch_progress.success[: len(successes)] = torch.tensor(successes)
    return term(env, torch.arange(len(successes)), **PARAMS)


def test_the_spread_widens_after_a_window_of_success_and_only_then():
    env = _env()
    term = stitch_spread(CurriculumTermCfg(func=stitch_spread, params=PARAMS), env)
    assert env._stitch_targets.spread == 0.0
    assert _end(term, env, [True, True, False, False])["spread"] == 0.0
    logged = _end(term, env, [True, True, True, True])
    assert logged["spread"] == 0.25 and logged["success_rate"] == 1.0
    logged = _end(term, env, [True, True])
    assert logged["spread"] == 0.25 and logged["success_rate"] == 1.0, "a whole window at the new spread first"
    assert _end(term, env, [True, True])["spread"] == 0.5


def test_the_first_reset_ends_no_episode():
    env = _env()
    env.episode_length_buf[:] = 0
    term = stitch_spread(CurriculumTermCfg(func=stitch_spread, params=PARAMS), env)
    logged = term(env, slice(None), **PARAMS)
    assert term.ended == 0 and logged["success_rate"] == 0.0 and logged["spread"] == 0.0


def test_errors_are_logged_once_measured():
    env = _env()
    term = stitch_spread(CurriculumTermCfg(func=stitch_spread, params=PARAMS), env)
    assert "exit_error_mm" not in _end(term, env, [False])
    env._stitch_progress.exit_error_m[0] = 0.002
    assert abs(_end(term, env, [True])["exit_error_mm"] - 2.0) < 1e-4
