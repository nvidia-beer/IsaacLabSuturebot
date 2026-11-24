#!/usr/bin/env python3
"""CPU-only diagnostic of parent SIGINT forwarding; MPS control is a local stub."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe(launcher, *, uv=None):
    with tempfile.TemporaryDirectory(prefix="suture-mps-interrupt-probe-") as temporary:
        root = Path(temporary)
        control = root / "nvidia-cuda-mps-control"
        control.write_text(
            '#!/bin/sh\nif [ "$1" = "-d" ]; then command=start; else read command; fi\n'
            'printf "%s %s\\n" "$command" "$CUDA_MPS_PIPE_DIRECTORY" >> "$CONTROL_PROBE_LOG"\n'
        )
        control.chmod(0o755)
        ready, saved = root / "ready", root / "saved"
        program = (
            "import signal,time\nfrom pathlib import Path\n"
            "def interrupt(*_):\n    time.sleep(3)\n"
            f"    Path({str(saved)!r}).write_text('accepted partial evidence')\n"
            "    raise SystemExit(130)\n"
            "signal.signal(signal.SIGINT,interrupt)\n"
            f"Path({str(ready)!r}).write_text('ready')\n"
            "while True: time.sleep(1)\n"
        )
        application = [sys.executable, "-c", program]
        if uv is not None:
            application = [
                uv,
                "run",
                "--offline",
                "--no-project",
                "--python",
                sys.executable,
                "python",
                "-c",
                program,
            ]
        environment = dict(os.environ)
        environment.update(
            PATH=str(root) + os.pathsep + environment["PATH"],
            TMPDIR=str(root),
            UV_CACHE_DIR=str(root / "uv-cache"),
            CONTROL_PROBE_LOG=str(root / "control.log"),
            SUTUREBOT_INTERRUPT_GRACE_SECONDS="10",
        )
        process = subprocess.Popen(
            [sys.executable, str(launcher), *application],
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            application_ready = ready.exists()
            started = time.monotonic()
            if application_ready:
                process.send_signal(signal.SIGINT)
            else:
                process.terminate()
            stdout, stderr = process.communicate(timeout=30)
            return {
                "application": "uv run --offline --no-project --python INTERPRETER python"
                if uv
                else "direct INTERPRETER",
                "application_ready_before_interrupt": application_ready,
                "interrupt_target": "launcher PID; launcher forwards only to owned command parent",
                "configured_grace_seconds": 10,
                "handler_save_delay_seconds": 3,
                "saved_artifact": saved.exists(),
                "saved_content": saved.read_text() if saved.exists() else None,
                "exit_status": process.returncode,
                "seconds_after_interrupt": time.monotonic() - started,
                "stub_control_events": (root / "control.log").read_text().splitlines(),
                "stdout": stdout,
                "stderr": stderr,
            }
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/mps_interrupt_cpu.json"))
    args = parser.parse_args()
    launcher = Path(__file__).resolve().with_name("with_mps.py")
    uv = shutil.which("uv")
    direct = probe(launcher)
    wrapped = probe(launcher, uv=uv) if uv else None
    report = {
        "schema_version": 1,
        "scope": "CPU subprocess signal/cleanup diagnostic with fake MPS control; no GPU or physical evaluation",
        "launcher_sha256": sha256(launcher),
        "diagnostic_sha256": sha256(__file__),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "uv_executable": uv,
        "uv_version": subprocess.check_output([uv, "--version"], text=True).strip() if uv else None,
        "direct": direct,
        "uv_run": wrapped,
        "direct_executable_contract_verified": direct["application_ready_before_interrupt"]
        and direct["saved_artifact"],
        "uv_forwarding_limitation_observed": (
            wrapped["application_ready_before_interrupt"] and not wrapped["saved_artifact"] if wrapped else None
        ),
        "interpretation": "Use a direct venv executable for graceful interruption; normal uv execution is not tested here",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "direct_verified": report["direct_executable_contract_verified"],
                "uv_limitation_observed": report["uv_forwarding_limitation_observed"],
            }
        )
    )
    if not report["direct_executable_contract_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
