#!/usr/bin/env bash
set -euo pipefail

for metadata in pyproject.toml uv.lock third_party/newton-solver-suturebot/pyproject.toml; do
    if ! cmp -s "/workspace/$metadata" "/opt/suturebot-metadata/$metadata"; then
        printf 'Container dependency metadata differs: %s. Rebuild with ./docker/build.sh.\n' "$metadata" >&2
        exit 1
    fi
done

if [[ ${1:-} == --mps ]]; then
    shift
    for binary in nvidia-cuda-mps-control nvidia-cuda-mps-server; do
        if ! command -v "$binary" >/dev/null 2>&1; then
            printf 'Missing %s. Check NVIDIA Container Toolkit compute support, or omit --mps.\n' "$binary" >&2
            exit 127
        fi
    done
    set -- python3 /workspace/scripts/with_mps.py "$@"
fi
if (($# == 0)); then set -- bash; fi
exec "$@"
