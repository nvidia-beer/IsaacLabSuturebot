#!/usr/bin/env bash
# Run one command and its workers through an owned, isolated CUDA MPS daemon.
# No GPU compute mode or existing MPS daemon is changed. Logs remain in /tmp.
# For graceful interruption, launch the application directly, for example
# .venv/bin/python -m isaaclab_suturebot.evaluate. The installed `uv run` does
# not forward a parent-only SIGINT to Python; sync the environment beforehand.
set -euo pipefail
set +m

if [[ "${1:-}" == "--" ]]; then
    shift
fi
if [[ $# -eq 0 ]]; then
    printf 'Usage: %s [--] command [arguments ...]\n' "$0" >&2
    exit 2
fi
interrupt_grace_seconds=${SUTUREBOT_INTERRUPT_GRACE_SECONDS:-10}
if [[ ! "$interrupt_grace_seconds" =~ ^[1-9][0-9]{0,2}$ ]] || (( interrupt_grace_seconds > 120 )); then
    printf 'SUTUREBOT_INTERRUPT_GRACE_SECONDS must be an integer from 1 to 120\n' >&2
    exit 2
fi
for dependency in nvidia-cuda-mps-control setsid timeout env; do
    if ! command -v "$dependency" >/dev/null 2>&1; then
        printf 'Required executable not found: %s\n' "$dependency" >&2
        exit 127
    fi
done

control=$(command -v nvidia-cuda-mps-control)
mps_directory=$(mktemp -d "${TMPDIR:-/tmp}/isaaclab-suturebot-mps.XXXXXXXX")
mkdir -m 700 "$mps_directory/pipe" "$mps_directory/log"
export CUDA_MPS_PIPE_DIRECTORY="$mps_directory/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_directory/log"
# Set these before child Python imports NumPy or a native BLAS runtime.
export OPENBLAS_NUM_THREADS="${SUTUREBOT_CPU_THREADS:-1}"
export OMP_NUM_THREADS="${SUTUREBOT_CPU_THREADS:-1}"
export MKL_NUM_THREADS="${SUTUREBOT_CPU_THREADS:-1}"
command_pid=''
daemon_started=0
signal_received=''

cleanup() {
    local status=$?
    trap - EXIT
    trap '' INT TERM HUP
    # The command has its own session/process group. Only that owned group is
    # signaled, including any remaining spawned workers after an interruption.
    if [[ -n "$command_pid" ]]; then
        if [[ "$signal_received" == INT ]]; then
            # The parent may be saving a trace/video and closing its workers.
            # Keep the MPS daemon alive until that bounded opportunity ends.
            for ((attempt = 0; attempt < interrupt_grace_seconds * 20; attempt++)); do
                kill -0 -- "$command_pid" 2>/dev/null || break
                sleep 0.05
            done
        elif [[ -n "$signal_received" ]]; then
            for ((attempt = 0; attempt < 40; attempt++)); do
                kill -0 -- "-$command_pid" 2>/dev/null || break
                sleep 0.05
            done
        fi
        if kill -0 -- "-$command_pid" 2>/dev/null; then
            printf 'Stopping remaining owned command group %s\n' "$command_pid" >&2
            kill -TERM -- "-$command_pid" 2>/dev/null || true
            for ((attempt = 0; attempt < 100; attempt++)); do
                kill -0 -- "-$command_pid" 2>/dev/null || break
                sleep 0.05
            done
            kill -KILL -- "-$command_pid" 2>/dev/null || true
        fi
        wait "$command_pid" 2>/dev/null || true
    fi
    if [[ "$daemon_started" == 1 ]]; then
        if ! timeout 10 "$control" <<< 'quit' >"$mps_directory/cleanup.log" 2>&1; then
            printf 'MPS cleanup failed; inspect %s\n' "$mps_directory/cleanup.log" >&2
            if [[ "$status" == 0 ]]; then status=1; fi
        fi
    fi
    printf 'MPS logs: %s\n' "$mps_directory" >&2
    return "$status"
}

forward_signal() {
    signal_received=$1
    if [[ -n "$command_pid" ]]; then
        if [[ "$1" == INT ]]; then
            printf 'Forwarding SIGINT to command %s; allowing up to %ss before group cleanup\n' \
                "$command_pid" "$interrupt_grace_seconds" >&2
            kill -INT -- "$command_pid" 2>/dev/null || true
        else
            kill -s "$1" -- "-$command_pid" 2>/dev/null || true
        fi
    fi
    exit "$2"
}
trap cleanup EXIT
trap 'forward_signal INT 130' INT
trap 'forward_signal TERM 143' TERM
trap 'forward_signal HUP 129' HUP

if ! "$control" -d >"$mps_directory/startup.log" 2>&1; then
    printf 'Could not start private MPS daemon; inspect %s\n' "$mps_directory/startup.log" >&2
    exit 1
fi
daemon_started=1
printf 'Private CUDA MPS pipe: %s\n' "$CUDA_MPS_PIPE_DIRECTORY" >&2
# Bash background commands inherit ignored SIGINT, which Python intentionally
# preserves. Reset dispositions before exec so both direct Ctrl-C/SIGINT and
# signals forwarded by this wrapper reach an ordinary Python command.
setsid -- env --default-signal=INT --default-signal=TERM --default-signal=HUP -- "$@" &
command_pid=$!
status=0
wait "$command_pid" || status=$?
exit "$status"
