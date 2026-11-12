"""The optional launcher owns its daemon/group and preserves command outcomes."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).parents[1] / "scripts/with_mps.sh"


@pytest.fixture
def control_stub(tmp_path):
    log = tmp_path / "control.log"
    control = tmp_path / "nvidia-cuda-mps-control"
    control.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-d" ]]; then command=start; else read -r command; fi\n'
        'printf "%s %s\\n" "$command" "$CUDA_MPS_PIPE_DIRECTORY" >> "$CONTROL_TEST_LOG"\n'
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
        ["bash", str(LAUNCHER), "--", sys.executable, "-c", f"raise SystemExit({status})"],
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


@pytest.mark.parametrize("received, expected", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
@pytest.mark.parametrize("recipient", ["wrapper", "command"])
def test_default_python_signals_and_owned_daemon_cleanup(control_stub, tmp_path, received, expected, recipient):
    environment, log = control_stub
    ready = tmp_path / "ready"
    # Use Python's ordinary handlers: installing a custom one would hide the
    # ignored SIGINT disposition inherited from Bash background commands.
    program = (
        f"from pathlib import Path; import os, time; Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    process = subprocess.Popen(
        ["bash", str(LAUNCHER), sys.executable, "-c", program],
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
