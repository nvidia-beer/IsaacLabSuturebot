#!/usr/bin/env bash
set -euo pipefail

for metadata in pyproject.toml uv.lock third_party/newton-solver-suturebot/pyproject.toml; do
    if ! cmp -s "/workspace/$metadata" "/opt/suturebot-metadata/$metadata"; then
        printf 'Container dependency metadata differs: %s. Rebuild with ./docker/build.sh.\n' "$metadata" >&2
        exit 1
    fi
done

ovrtx_bin=/opt/venv/lib/python3.12/site-packages/ovrtx/bin
ovrtx_cache=$(readlink "$ovrtx_bin/cache")
export OVRTX_SHADER_CACHE_PATH=${ovrtx_cache%/package}/driver
mkdir -p "$OVRTX_SHADER_CACHE_PATH"
if [[ ! -d $ovrtx_cache ]]; then
    cp -r "$ovrtx_bin/cache.shipped" "$ovrtx_cache.partial"
    mv "$ovrtx_cache.partial" "$ovrtx_cache"
fi

if (($# == 0)); then set -- bash; fi
# A shell at a terminal starts with the menu of the task's commands; the shell follows the chosen one, or Enter.
if [[ $* == bash && -t 0 && -t 1 ]]; then suturebot || true; fi
exec "$@"
