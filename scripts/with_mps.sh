#!/usr/bin/env bash
# Run one command and its workers through an owned, isolated CUDA MPS daemon.
# No GPU compute mode or existing MPS daemon is changed. Logs remain in /tmp.
set -euo pipefail
set +m

if [[ "${1:-}" == "--" ]]; then
    shift
fi
if [[ $# -eq 0 ]]; then
    printf 'Usage: %s [--] command [arguments ...]\n' "$0" >&2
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
signal_received=0

cleanup() {
    local status=$?
    trap - EXIT
    trap '' INT TERM HUP
    # The command has its own session/process group. Only that owned group is
    # signaled, including any remaining spawned workers after an interruption.
    if [[ -n "$command_pid" ]]; then
        if [[ "$signal_received" == 1 ]]; then
            for ((attempt = 0; attempt < 40; attempt++)); do
                kill -0 -- "-$command_pid" 2>/dev/null || break
                sleep 0.05
            done
        fi
        if kill -0 -- "-$command_pid" 2>/dev/null; then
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
    signal_received=1
    if [[ -n "$command_pid" ]]; then
        kill -s "$1" -- "-$command_pid" 2>/dev/null || true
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
