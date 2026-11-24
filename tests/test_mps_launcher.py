"""The optional launcher owns its daemon/group and preserves command outcomes."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).parents[1] / "scripts/with_mps.py"


@pytest.fixture
def control_stub(tmp_path):
    log = tmp_path / "control.log"
    control = tmp_path / "nvidia-cuda-mps-control"
    control.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-d" ]]; then command=start; else read -r command; fi\n'
        'printf "%s %s\\n" "$command" "$CUDA_MPS_PIPE_DIRECTORY" >> "$CONTROL_TEST_LOG"\n'
        'if [[ "$command" == start ]]; then\n'
        '    if [[ -n "${CONTROL_START_SIGNAL:-}" ]]; then kill -s "$CONTROL_START_SIGNAL" "$PPID"; fi\n'
        '    exit "${CONTROL_START_STATUS:-0}"\n'
        "fi\n"
        'exit "${CONTROL_QUIT_STATUS:-0}"\n'
    )
    control.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        PATH=f"{tmp_path}{os.pathsep}{environment['PATH']}",
        CONTROL_TEST_LOG=str(log),
        CUDA_MPS_PIPE_DIRECTORY="/tmp/unrelated-existing-mps",
        TMPDIR=str(tmp_path),
    )
    return environment, log


@pytest.mark.parametrize("status", [0, 7])
def test_command_status_and_only_private_daemon_cleanup(control_stub, status):
    environment, log = control_stub
    result = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            "--",
            sys.executable,
            "-c",
            f"raise SystemExit({status})",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == status, result.stderr
    start, stop = log.read_text().splitlines()
    assert start.startswith("start ")
    assert stop == start.replace("start ", "quit ", 1)
    assert "/unrelated-existing-mps" not in start


def test_arguments_and_environment(control_stub):
    environment, log = control_stub
    environment["SUTUREBOT_CPU_THREADS"] = "2"
    arguments = [
        "two words",
        "",
        "$(must-not-execute)",
        "--option=value",
        "quoted'\"text",
    ]
    names = (
        "CUDA_MPS_PIPE_DIRECTORY",
        "CUDA_MPS_LOG_DIRECTORY",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    )
    program = f"import json, os, sys; print(json.dumps([sys.argv[1:], {{key: os.environ[key] for key in {names!r}}}]))"
    launcher = [sys.executable, str(LAUNCHER)]
    result = subprocess.run(
        [*launcher, "--", sys.executable, "-c", program, *arguments],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    # The launcher may print its pipe path before the application's JSON.
    received, child_environment = json.loads(result.stdout.splitlines()[-1])
    assert received == arguments
    private_pipe = child_environment["CUDA_MPS_PIPE_DIRECTORY"]
    assert log.read_text().splitlines() == [
        f"start {private_pipe}",
        f"quit {private_pipe}",
    ]
    assert private_pipe != environment["CUDA_MPS_PIPE_DIRECTORY"]
    assert Path(private_pipe).parent == Path(child_environment["CUDA_MPS_LOG_DIRECTORY"]).parent
    assert all(child_environment[name] == "2" for name in names[2:])


def test_missing_application_preserves_not_found_status_and_stops_daemon(control_stub, tmp_path):
    environment, log = control_stub
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), str(tmp_path / "missing-application")],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 127, result.stderr
    start, stop = log.read_text().splitlines()
    assert stop == start.replace("start ", "quit ", 1)


def test_daemon_start_failure_does_not_launch_application(control_stub, tmp_path):
    environment, log = control_stub
    environment["CONTROL_START_STATUS"] = "9"
    marker = tmp_path / "application-ran"
    result = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker)!r}).touch()",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0, result.stderr
    assert not marker.exists()
    assert len(log.read_text().splitlines()) == 1
    assert log.read_text().startswith("start ")


@pytest.mark.parametrize("received, expected", [("INT", 130), ("TERM", 143), ("HUP", 129)])
def test_signal_during_failed_daemon_start_preserves_signal_status(control_stub, tmp_path, received, expected):
    environment, log = control_stub
    environment.update(CONTROL_START_STATUS="9", CONTROL_START_SIGNAL=received)
    marker = tmp_path / "application-ran"
    result = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker)!r}).touch()",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == expected, result.stderr
    assert not marker.exists()
    events = log.read_text().splitlines()
    assert len(events) == 1 and events[0].startswith("start ")


@pytest.mark.parametrize("application_status", [0, 7])
def test_daemon_cleanup_failure_preserves_application_failure(control_stub, application_status):
    environment, log = control_stub
    environment["CONTROL_QUIT_STATUS"] = "9"
    result = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            sys.executable,
            "-c",
            f"raise SystemExit({application_status})",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == (application_status or 1), result.stderr
    assert "MPS cleanup failed" in result.stderr
    assert log.read_text().splitlines()[-1].startswith("quit ")


@pytest.mark.parametrize(
    "received, expected",
    [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)],
)
@pytest.mark.parametrize("recipient", ["wrapper", "command"])
def test_default_python_signals_and_owned_daemon_cleanup(control_stub, tmp_path, received, expected, recipient):
    environment, log = control_stub
    ready = tmp_path / "ready"
    # Ordinary Python handlers verify signals work without application setup.
    program = (
        f"from pathlib import Path; import os, time; Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    process = subprocess.Popen(
        [sys.executable, str(LAUNCHER), sys.executable, "-c", program],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while (not ready.exists() or not ready.read_text()) and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        recipient_pid = process.pid if recipient == "wrapper" else int(ready.read_text())
        os.kill(recipient_pid, received)
        _, error = process.communicate(timeout=15)
        assert process.returncode == expected, error
        if received == signal.SIGINT:
            assert "KeyboardInterrupt" in error
        assert log.read_text().splitlines()[-1].startswith("quit ")
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=15)


@pytest.mark.parametrize("delivery", ["direct", "gnu_timeout"])
def test_interrupt_allows_delayed_save_before_owned_worker_cleanup(control_stub, tmp_path, delivery):
    environment, log = control_stub
    ready, saved = tmp_path / "ready", tmp_path / "saved.json"
    worker_ready, worker_interrupted = (
        tmp_path / "worker.ready",
        tmp_path / "worker.interrupted",
    )
    worker_program = (
        "from pathlib import Path; import os, signal, time; "
        f"signal.signal(signal.SIGINT, lambda *_: Path({str(worker_interrupted)!r}).write_text('interrupted')); "
        f"Path({str(worker_ready)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    program = (
        "from pathlib import Path\nimport os, signal, subprocess, sys, time\n"
        f"worker = subprocess.Popen([sys.executable, '-c', {worker_program!r}])\n"
        f"while not Path({str(worker_ready)!r}).exists(): time.sleep(0.01)\n"
        "def interrupt(*_):\n"
        "    time.sleep(3)\n"
        f"    Path({str(saved)!r}).write_text('accepted partial evidence')\n"
        "    worker.terminate()\n    worker.wait(timeout=2)\n    raise SystemExit(130)\n"
        "signal.signal(signal.SIGINT, interrupt)\n"
        f"Path({str(ready)!r}).write_text(str(os.getpid()))\n"
        "while True: time.sleep(1)\n"
    )
    command = [sys.executable, str(LAUNCHER), sys.executable, "-c", program]
    if delivery == "gnu_timeout":
        command = ["timeout", "--signal=INT", "--kill-after=15s", "1s", *command]
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        if delivery == "direct":
            process.send_signal(signal.SIGINT)
        _, error = process.communicate(timeout=20)
        assert process.returncode == (130 if delivery == "direct" else 124), error
        assert saved.exists(), "Launcher stopped the parent before its three-second artifact save"
        assert saved.read_text() == "accepted partial evidence"
        assert not worker_interrupted.exists(), "Initial SIGINT must reach the parent without interrupting its workers"
        assert log.read_text().splitlines()[-1].startswith("quit ")
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=20)


@pytest.mark.parametrize("grace", ["0", "-1", "1.5", "nan", "121", "999999999999999999999"])
def test_invalid_interrupt_grace_rejected_before_starting_daemon(control_stub, grace):
    environment, log = control_stub
    environment["SUTUREBOT_INTERRUPT_GRACE_SECONDS"] = grace
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "true"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 2 and "integer from 1 to 120" in result.stderr
    assert not log.exists()


def test_unresponsive_parent_and_worker_are_bounded_and_group_killed(control_stub, tmp_path):
    environment, log = control_stub
    environment["SUTUREBOT_INTERRUPT_GRACE_SECONDS"] = "1"
    ready, worker_ready = tmp_path / "ready", tmp_path / "worker.ready"
    worker_program = (
        "from pathlib import Path; import os, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN); "
        f"Path({str(worker_ready)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    program = (
        "from pathlib import Path\nimport os, signal, subprocess, sys, time\n"
        f"worker = subprocess.Popen([sys.executable, '-c', {worker_program!r}])\n"
        f"while not Path({str(worker_ready)!r}).exists(): time.sleep(0.01)\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        f"Path({str(ready)!r}).write_text(str(os.getpid()))\n"
        "while True: time.sleep(1)\n"
    )
    process = subprocess.Popen(
        [sys.executable, str(LAUNCHER), sys.executable, "-c", program],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists() and worker_ready.exists()
        started = time.monotonic()
        process.send_signal(signal.SIGINT)
        _, error = process.communicate(timeout=15)
        assert process.returncode == 130, error
        assert 1 <= time.monotonic() - started < 12
        assert "Stopping remaining owned command group" in error
        assert log.read_text().splitlines()[-1].startswith("quit ")
        for pid_file in (ready, worker_ready):
            status_path = Path(f"/proc/{pid_file.read_text()}/stat")
            # A just-orphaned zombie awaits init's reap but is no longer running.
            if status_path.exists():
                assert status_path.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=15)
