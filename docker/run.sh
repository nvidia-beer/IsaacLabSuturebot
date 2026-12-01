#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image=${SUTUREBOT_IMAGE:-isaaclab-suturebot:local}
cache_dir=${SUTUREBOT_CACHE_DIR:-$project_dir/.cache/docker}
cpu=0
platform=()
usage() {
    cat <<'EOF'
Usage: ./docker/run.sh [OPTIONS] [--] [COMMAND [ARGUMENTS...]]

Run COMMAND (default bash) in the container, in the checkout mounted at /workspace.

A command of the task (train, play, zero, demo, profile, test) runs through the container's `suturebot` shortcut
(docker/suturebot): `./docker/run.sh train --num_envs 16` is `suturebot train --num_envs 16`. Without a COMMAND the
container opens with the shortcut's menu of them, and then a shell. Any other COMMAND runs as it is.

The container has no display: the demo and a visualizer (--visualizer newton_gl or newton_rtx) render offscreen and
stream their frames to http://localhost:8090. The container shares the host's network for that page, the WebRTC
signalling port 49100 and the media port (UDP 47998).

Options:
  --cpu            Omit GPU access; intended for CPU tests and shell commands
  --image TAG      Override SUTUREBOT_IMAGE (default isaaclab-suturebot:local)
  --platform ARCH  Select the image architecture (native GPU architecture required)
  -h, --help       Show this help

Python is /opt/venv/bin/python. SUTUREBOT_CACHE_DIR overrides the persistent cache directory.
EOF
}
while (($#)); do
    case "$1" in
        --image|--platform)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2; exit 2
            fi
            if [[ $1 == --image ]]; then image=$2; else platform=(--platform "$2"); fi
            shift 2 ;;
        --cpu) cpu=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        -*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
        *) break ;;
    esac
done
case "${1-}" in
    train|play|zero|demo|profile|test) set -- suturebot "$@" ;;
    "") set -- bash ;;
esac

docker_args=(run --rm --init --stop-signal SIGINT --stop-timeout 30 --shm-size 16g --network host
    --user "$(id -u):$(id -g)" --workdir /workspace
    --mount "type=bind,source=$project_dir,target=/workspace")
if [[ -t 0 ]]; then docker_args+=(-i); fi
if [[ -t 0 && -t 1 ]]; then docker_args+=(-t); fi
if ((cpu)); then
    docker_args+=(--env CUDA_VISIBLE_DEVICES= --env NVIDIA_VISIBLE_DEVICES=void)
else
    # The NVIDIA runtime injects the EGL and Vulkan drivers, which the OpenGL and RTX viewers render with.
    docker_args+=(--runtime=nvidia --gpus all --env NVIDIA_DRIVER_CAPABILITIES=all)
fi
mkdir -p -- "$cache_dir"/{home,uv,warp,cuda,matplotlib}
cache_dir=$(cd -- "$cache_dir" && pwd)
docker_args+=(--mount "type=bind,source=$cache_dir,target=/cache")
exec docker "${docker_args[@]}" "${platform[@]}" "$image" "$@"
