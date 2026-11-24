#!/usr/bin/env python3
"""Run a command and its workers with a private NVIDIA CUDA MPS daemon.

Launch Python/venv executables directly so Ctrl-C can reach the application
parent, which may need its workers alive while saving and closing a run.
Only the standard library is needed; CUDA is initialized by the application.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HANDLED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def report(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class ManagedCommand:
    """Keep the application and its descendants in an owned process group."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.received_signal: int | None = None

    def request_stop(self, signum: int, _frame) -> None:
        # Record the first signal, including during daemon/application startup.
        # Handle it in run(), where the child PID is known and cleanup is safe.
        if self.received_signal is None:
            self.received_signal = signum

    def signal_group(self, signum: int) -> None:
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signum)
            except ProcessLookupError:
                pass

    def group_exists(self) -> bool:
        if self.process is None:
            return False
        self.process.poll()  # Reap an exited parent before checking its group.
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    def wait_for_group(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while self.group_exists() and time.monotonic() < deadline:
            time.sleep(0.05)

    def run(self, arguments: list[str], environment: dict[str, str], grace: int) -> int:
        if self.received_signal is None:
            self.process = subprocess.Popen(arguments, env=environment, start_new_session=True)
        while self.received_signal is None:
            try:
                status = self.process.wait(timeout=0.1)
                # Python reports signal deaths as negative numbers; shells use 128+signal.
                return status if status >= 0 else 128 - status
            except subprocess.TimeoutExpired:
                pass

        if self.process is not None:
            if self.received_signal == signal.SIGINT:
                report(f"Forwarding SIGINT to command {self.process.pid}; allowing up to {grace}s before group cleanup")
                self.process.send_signal(signal.SIGINT)
                try:
                    self.process.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    pass
            else:
                self.signal_group(self.received_signal)
                self.wait_for_group(2)
        return 128 + self.received_signal

    def close(self) -> None:
        if self.group_exists():
            report(f"Stopping remaining owned command group {self.process.pid}")
            self.signal_group(signal.SIGTERM)
            self.wait_for_group(5)
            if self.group_exists():
                self.signal_group(signal.SIGKILL)
        if self.process is not None:
            self.process.wait(timeout=5)


def mps_environment(directory: Path) -> dict[str, str]:
    environment = os.environ.copy()
    for name in ("pipe", "log"):
        (directory / name).mkdir(mode=0o700)
    environment["CUDA_MPS_PIPE_DIRECTORY"] = str(directory / "pipe")
    environment["CUDA_MPS_LOG_DIRECTORY"] = str(directory / "log")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = environment.get("SUTUREBOT_CPU_THREADS") or "1"
    return environment


def stop_daemon(control: str, environment: dict[str, str], directory: Path) -> bool:
    try:
        with (directory / "cleanup.log").open("w") as log:
            subprocess.run(
                [control],
                input="quit\n",
                text=True,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=10,
                check=True,
            )
        return True
    except (OSError, subprocess.SubprocessError) as error:
        report(f"MPS cleanup failed; inspect {directory / 'cleanup.log'}: {error}")
        return False


def main(arguments: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    if not arguments or arguments[0] in ("-h", "--help"):
        print("Usage: with_mps.py [--] command [arguments ...]")
        return 0 if arguments else 2
    if arguments[0] == "--":
        arguments.pop(0)
    if not arguments:
        report("Expected a command after --.")
        return 2

    grace = os.environ.get("SUTUREBOT_INTERRUPT_GRACE_SECONDS", "10")
    if not re.fullmatch(r"[1-9][0-9]{0,2}", grace) or int(grace) > 120:
        report("SUTUREBOT_INTERRUPT_GRACE_SECONDS must be an integer from 1 to 120")
        return 2
    control = shutil.which("nvidia-cuda-mps-control")
    if control is None:
        report("Required executable not found: nvidia-cuda-mps-control")
        return 127

    directory = Path(tempfile.mkdtemp(prefix="isaaclab-suturebot-mps."))
    environment = mps_environment(directory)
    command = ManagedCommand()
    previous_handlers = {sig: signal.signal(sig, command.request_stop) for sig in HANDLED_SIGNALS}
    daemon_started = False
    status = 1
    try:
        with (directory / "startup.log").open("w") as log:
            result = subprocess.run([control, "-d"], env=environment, stdout=log, stderr=subprocess.STDOUT)
        daemon_started = result.returncode == 0
        if daemon_started:
            report(f"Private CUDA MPS pipe: {environment['CUDA_MPS_PIPE_DIRECTORY']}")
            try:
                status = command.run(arguments, environment, int(grace))
            except FileNotFoundError:
                report(f"Command not found: {arguments[0]}")
                status = 127
            except PermissionError:
                report(f"Command is not executable: {arguments[0]}")
                status = 126
        else:
            report(f"Could not start private MPS daemon; inspect {directory / 'startup.log'}")
    except OSError as error:
        report(f"MPS launcher failed: {error}")
    finally:
        # Keep the daemon available until the application and its workers stop.
        # Repeated terminal signals must not interrupt this cleanup.
        for sig in HANDLED_SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
        try:
            command.close()
        except (OSError, subprocess.TimeoutExpired) as error:
            report(f"Command cleanup failed: {error}")
            status = status or 1
        if daemon_started and not stop_daemon(control, environment, directory):
            status = status or 1
        report(f"MPS logs: {directory}")
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    # An interrupt during daemon startup keeps its shell-style exit status too.
    if command.received_signal is not None:
        return 128 + command.received_signal
    return status


if __name__ == "__main__":
    raise SystemExit(main())
