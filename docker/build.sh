#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image=${SUTUREBOT_IMAGE:-isaaclab-suturebot:local}
options=()
usage() {
    cat <<'EOF'
Usage: ./docker/build.sh [--image TAG] [--platform linux/arm64|linux/amd64] [-- DOCKER_BUILD_OPTIONS...]
Build the locked Python 3.12 / CUDA 13 / Newton / Isaac Lab environment.
EOF
}
while (($#)); do
    case "$1" in
        --image|--platform)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2; exit 2
            fi
            if [[ $1 == --image ]]; then image=$2; else options+=(--platform "$2"); fi
            shift 2 ;;
        --) shift; options+=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown build option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ ! -f $project_dir/third_party/newton-solver-suturebot/pyproject.toml ]]; then
    printf 'Initialize the solver first: git submodule update --init --recursive\n' >&2
    exit 1
fi
exec docker build --tag "$image" --file "$project_dir/docker/Dockerfile" "${options[@]}" "$project_dir"
