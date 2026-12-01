"""The container's ``suturebot`` shortcut (docker/suturebot): what its commands run, and what its menu picks."""

import os
import pty
import shutil
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TASK = "SutureBot-Needle-Insertion-dVRK"
RUNS = "logs/rsl_rl/dvrk_needle_insertion_state"


def _checkout(folder: Path) -> tuple[list[str], dict]:
    """A stand-in checkout in ``folder``: the shortcut, and programs that print what they are run with."""
    (folder / "docker").mkdir()
    shutil.copy(PROJECT / "docker/suturebot", folder / "docker/suturebot")
    (folder / "bin").mkdir()
    for program in ("isaaclab", "python"):
        (folder / "bin" / program).write_text('#!/bin/sh\necho "$(basename "$0")" "$@"\n')
        (folder / "bin" / program).chmod(0o755)
    return [str(folder / "docker/suturebot")], {**os.environ, "PATH": f"{folder / 'bin'}:{os.environ['PATH']}"}


def _run(command: list[str], environment: dict, typed: str | None = None) -> subprocess.CompletedProcess:
    """Run ``command`` without a terminal, or at one with ``typed`` on its keyboard."""
    if typed is None:
        return subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    keyboard, terminal = pty.openpty()
    os.write(keyboard, typed.encode())
    try:
        return subprocess.run(command, env=environment, stdin=terminal, capture_output=True, text=True, timeout=30)
    finally:
        os.close(keyboard)
        os.close(terminal)


def test_the_shortcut_names_the_task_and_its_runs_as_the_project_does():
    config = PROJECT / "src/isaaclab_suturebot/tasks/needle_insertion/config/dvrk"
    assert f'id="{TASK}"' in (config / "__init__.py").read_text()
    assert f'experiment_name = "{Path(RUNS).name}"' in (config / "agents/rsl_rl_ppo_cfg.py").read_text()
    shortcut = (PROJECT / "docker/suturebot").read_text()
    assert f"task={TASK}\n" in shortcut and f"runs={RUNS}\n" in shortcut


def test_each_command_runs_its_program_with_the_task_in_front_and_the_arguments_after(tmp_path):
    command, environment = _checkout(tmp_path)
    task = f"--task {TASK} --visualizer none"
    for arguments, line in (
        ("train --num_envs 4", f"isaaclab train --rl_library rsl_rl {task} --num_envs 4"),
        ("play --checkpoint model.pt", f"isaaclab play --rl_library rsl_rl {task} --checkpoint model.pt"),
        ("zero --visualizer newton_gl", f"isaaclab zero_agent {task} --visualizer newton_gl"),
        ("demo --save_every 150", "python scripts/render_demo.py --save_every 150"),
        ("test -k actions", "python -m pytest -q -k actions"),
    ):
        ran = _run([*command, *arguments.split()], environment)
        assert (ran.returncode, ran.stdout.strip()) == (0, line), ran.stderr


def test_help_lists_the_commands_and_no_or_an_unknown_command_is_refused(tmp_path):
    command, environment = _checkout(tmp_path)
    shown = _run([*command, "--help"], environment)
    assert shown.returncode == 0
    assert all(f"  {name} " in shown.stdout for name in ("train", "play", "zero", "demo", "profile", "test"))
    # Without a terminal there is no menu, so a missing command is refused like an unknown one.
    for arguments in ([], ["deploy"]):
        refused = _run([*command, *arguments], environment)
        assert refused.returncode == 2 and "Usage: suturebot" in refused.stderr, arguments


def test_the_menu_plays_the_last_checkpoint_of_the_newest_run(tmp_path):
    command, environment = _checkout(tmp_path)
    assert "train first" in _run(command, environment, typed="2\n").stdout
    for run, iterations in (("2026-11-01_10-00-00", (99, 100)), ("2026-11-02_10-00-00", (0, 9, 10))):
        (tmp_path / RUNS / run).mkdir(parents=True)
        for iteration in iterations:
            (tmp_path / RUNS / run / f"model_{iteration}.pt").touch()
    # play is the second command; the first checkpoint; the OpenGL picture and the offered arguments by Enter.
    played = _run(command, environment, typed="2\n1\n\n\n").stdout.splitlines()
    assert played[-1].startswith("isaaclab play ") and played[-1].endswith(
        f"--checkpoint {tmp_path / RUNS}/2026-11-02_10-00-00/model_10.pt --num_envs 4 --visualizer newton_gl"
    )
    assert f"   2  {RUNS}/2026-11-01_10-00-00/model_100.pt" in played


def test_the_menu_takes_typed_arguments_and_leaves_on_an_empty_answer(tmp_path):
    command, environment = _checkout(tmp_path)
    trained = _run(command, environment, typed="seven\n1\n3\n--num_envs 2 --max_iterations 3\n")
    assert trained.stdout.splitlines()[-1].endswith("--visualizer none --num_envs 2 --max_iterations 3")
    left = _run(command, environment, typed="\n")
    assert left.returncode == 0 and "isaaclab" not in left.stdout


def test_the_menu_asks_for_a_picture_and_says_where_to_watch_it(tmp_path):
    command, environment = _checkout(tmp_path)
    # zero is the third command; the offered arguments by Enter. The picture: OpenGL by Enter, path-traced, none.
    for typed, picture in (("\n", " --visualizer newton_gl"), ("2\n", " --visualizer newton_rtx"), ("3\n", "")):
        stepped = _run(command, environment, typed=f"3\n{typed}\n").stdout.splitlines()
        assert stepped[-1].endswith(f"--visualizer none --num_envs 2 --max_steps 60{picture}"), typed
        assert ("Watch at http://localhost:8090" in stepped) == bool(picture), typed
    # The demo is the fourth command: OpenGL by Enter, or its own path-traced frames; it always has a picture.
    for typed, picture in (("\n", " --visualizer newton_gl"), ("2\n", "")):
        shown = _run(command, environment, typed=f"4\n{typed}\n").stdout.splitlines()
        assert shown[-1] == f"python scripts/render_demo.py{picture}", typed
        assert "Watch at http://localhost:8090" in shown, typed
    # The unit tests show nothing.
    assert "Watch at" not in _run(command, environment, typed="6\n\n").stdout
