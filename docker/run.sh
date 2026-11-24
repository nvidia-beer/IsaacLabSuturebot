#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image=${SUTUREBOT_IMAGE:-isaaclab-suturebot:local}
cache_dir=${SUTUREBOT_CACHE_DIR:-$project_dir/.cache/docker}
gui=0
cpu=0
mps=0
raw=0
platform=()
usage() {
    cat <<'EOF'
Usage: ./docker/run.sh [OPTIONS] [COMMAND [ARGUMENTS...]]

Commands:
  preview    Render eight physical-grasp stereo scenes to outputs/docker/stereo
  view       One live Newton scene; requires --gui (multiple scenes also need scale)
  scale      Validate eight parallel scenes; write outputs/docker/scaling.json
  native     Check the Isaac Lab environment using the container scaling gate
  train      Train using the container scaling gate (forward all training flags)
  play       GUI playback; requires --gui and a matching --checkpoint
  shell      Open bash (default)
  -- CMD...  Run an arbitrary command, preserving its arguments

Options (before COMMAND):
  --mps            Use a private CUDA MPS daemon for this run
  --gui            Forward the local X11/Xwayland display with its auth cookie
  --headless       Run without display access (default)
  --cpu            Omit GPU access; intended for CPU tests and shell commands
  --image TAG      Override SUTUREBOT_IMAGE (default isaaclab-suturebot:local)
  --platform ARCH  Select the image architecture (native GPU architecture required)
  -h, --help       Show this help

Source is mounted at /workspace; Python is /opt/venv/bin/python.
SUTUREBOT_CACHE_DIR overrides the persistent cache directory.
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
        --mps) mps=1; shift ;;
        --gui) gui=1; shift ;;
        --headless) gui=0; shift ;;
        --cpu) cpu=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) raw=1; shift; break ;;
        -*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
        *) break ;;
    esac
done
if ((cpu && mps)); then printf '%s\n' '--cpu and --mps cannot be combined.' >&2; exit 2; fi
if ((cpu && gui)); then printf '%s\n' '--cpu and --gui cannot be combined.' >&2; exit 2; fi
if ((raw && $# == 0)); then printf 'Expected a command after --.\n' >&2; exit 2; fi

command=${1:-shell}
if (($#)); then shift; fi
if ((raw)); then
    command_args=("$command" "$@")
else
case "$command" in
    preview) command_args=(python scripts/render_stereo.py --control-mode physical_grasp --num-envs 8 --width 192 --height 144 --output outputs/docker/stereo "$@") ;;
    scale) command_args=(suturebot-scale --control-mode physical_grasp --num-envs 8 --output outputs/docker/scaling.json "$@") ;;
    native) command_args=(python scripts/check_native.py --control-mode physical_grasp --gate outputs/docker/scaling.json --output outputs/docker/native "$@") ;;
    train) command_args=(suturebot-train --gate outputs/docker/scaling.json "$@") ;;
    view)
        if ((!gui)); then printf 'Live viewer needs --gui before view.\n' >&2; exit 2; fi
        command_args=(python scripts/view_scenes.py --gate outputs/docker/scaling.json "$@") ;;
    play)
        if ((!gui)); then printf 'Playback needs --gui before play.\n' >&2; exit 2; fi
        command_args=(suturebot-play --gate outputs/docker/scaling.json "$@") ;;
    shell) command_args=(bash "$@") ;;
    *) command_args=("$command" "$@") ;;
esac
fi

docker_args=(run --rm --init --stop-signal SIGINT --stop-timeout 30 --shm-size 16g
    --user "$(id -u):$(id -g)" --hostname "$(hostname)" --workdir /workspace
    --mount "type=bind,source=$project_dir,target=/workspace")
if [[ -t 0 ]]; then docker_args+=(-i); fi
if [[ -t 0 && -t 1 ]]; then docker_args+=(-t); fi
capabilities=compute,utility
if ((gui)); then
    case "${DISPLAY:-}" in
        :*|unix:*) ;;
        *) printf 'GUI needs a local DISPLAY, such as :0, from your desktop terminal.\n' >&2; exit 1 ;;
    esac
    authority=${XAUTHORITY:-${HOME}/.Xauthority}
    if [[ ! -f $authority || ! -r $authority || ! -d /tmp/.X11-unix ]]; then
        printf 'GUI needs a readable XAUTHORITY cookie and /tmp/.X11-unix.\n' >&2; exit 1
    fi
    authority=$(realpath -- "$authority")
    docker_args+=(--env "DISPLAY=$DISPLAY" --env XAUTHORITY=/tmp/suturebot.xauthority
        --mount type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix,readonly
        --mount "type=bind,source=$authority,target=/tmp/suturebot.xauthority,readonly")
    capabilities+=,graphics,display
fi
if ((cpu)); then
    docker_args+=(--env CUDA_VISIBLE_DEVICES= --env NVIDIA_VISIBLE_DEVICES=void)
else
    docker_args+=(--gpus all --env "NVIDIA_DRIVER_CAPABILITIES=$capabilities")
fi
mkdir -p -- "$cache_dir"/{home,uv,warp,cuda,matplotlib}
cache_dir=$(cd -- "$cache_dir" && pwd)
docker_args+=(--mount "type=bind,source=$cache_dir,target=/cache")
if ((mps)); then command_args=(--mps "${command_args[@]}"); fi
exec docker "${docker_args[@]}" "${platform[@]}" "$image" "${command_args[@]}"
