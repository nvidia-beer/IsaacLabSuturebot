# syntax=docker/dockerfile:1
ARG UV_VERSION=0.13.6
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-runtime-ubuntu24.04
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# The Nsight Systems CLI that profiles the task (nsys/profile.sh), the version the solver's image pins: extracted on
# the build host, and only the CLI and its licenses copied into the image.
FROM --platform=$BUILDPLATFORM ${CUDA_IMAGE} AS nsight
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; \
    case "$TARGETARCH" in \
        amd64) \
            package=NsightSystems-linux-cli-public-2026.6.1.251-39333969.deb; \
            checksum=3455b6832266542fcf3b5a4c60a3abcdd1340444c7307c9ad20731efbeb0686a ;; \
        arm64) \
            package=nsight-systems-cli-2026.6.1_2026.6.1.251-1_arm64.deb; \
            checksum=0404d3a3db9f3930dc12118438124fcfbfe2812e78eb1cef06ad3d8589cd675f ;; \
        *) echo "Unsupported Nsight Systems architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    curl --fail --location --retry 3 \
        "https://developer.download.nvidia.com/devtools/repos/ubuntu2404/$TARGETARCH/$package" \
        --output /tmp/nsight.deb; \
    printf '%s  %s\n' "$checksum" /tmp/nsight.deb | sha256sum --check -; \
    test "$(dpkg-deb -f /tmp/nsight.deb Architecture)" = "$TARGETARCH"; \
    test "$(dpkg-deb -f /tmp/nsight.deb Version)" = '2026.6.1.251-266139333969v0'; \
    dpkg-deb --extract /tmp/nsight.deb /tmp/nsight; \
    mv /tmp/nsight/opt/nvidia/nsight-systems-cli/2026.6.1 /opt/nsight-systems; \
    rm -rf /tmp/nsight /tmp/nsight.deb

FROM ${CUDA_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git ffmpeg build-essential cmake pkg-config \
    python3.12 python3.12-dev python3.12-venv libpython3.12t64 \
    libglib2.0-0t64 libgl1 libegl1 libopengl0 libglu1-mesa libglfw3 libvulkan1 \
    libx11-6 libxext6 libxrandr2 libxinerama1 libxcursor1 libxi6 \
    libxrender1 libxfixes3 libxkbcommon0 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
COPY --from=nsight /opt/nsight-systems /opt/nsight-systems
RUN /opt/nsight-systems/bin/nsys --version

# OVRtx renders with Vulkan, whose loader finds the NVIDIA driver through this manifest. The NVIDIA runtime injects
# the driver's libGLX_nvidia.so.0 but not always the manifest.
RUN mkdir -p /etc/vulkan/icd.d && printf '%s\n' \
    '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' \
    > /etc/vulkan/icd.d/nvidia_icd.json

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:/opt/nsight-systems/bin:${PATH}"
WORKDIR /workspace
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra isaaclab --extra rtx --extra stream --extra profiling --python /usr/bin/python3.12
RUN python -c "import ctypes, isaaclab, torch, mujoco, newton, nvtx, ovrtx, ovstream; ctypes.CDLL('libpython3.12.so.1.0'); from pxr import Usd; import isaaclab_suturebot, newton_solver_suturebot"
# OVRtx compiles shaders into a cache inside its package, which ships with one. Runs keep it under the persistent
# /cache, by OVRtx version; the entrypoint fills it from the shipped cache on the first run. It also searches an MDL
# directory of its package that it cannot create as the container's user.
RUN bin=/opt/venv/lib/python3.12/site-packages/ovrtx/bin \
    && mkdir -p "$bin/mdl/omniverse_exts" \
    && version=$(python -c "import importlib.metadata as m; print(m.version('ovrtx'))") \
    && mv "$bin/cache" "$bin/cache.shipped" \
    && ln -s "/cache/ovrtx/$version/package" "$bin/cache"
# The browser client of ovstream's WebRTC stream, at the release of the installed ovstream; a visualizer's frames
# stream to it (isaaclab_suturebot.streaming).
ARG OVSTREAM_CLIENT=https://raw.githubusercontent.com/NVIDIA-Omniverse/ovstream/v0.3.0/examples/webrtc_client
ADD --checksum=sha256:4ea6c54a3f6afac3ed38cde6c6c6c91157cdd7d83454f0b2d611037f410f5d59 \
    ${OVSTREAM_CLIENT}/index.html /opt/ovstream/webrtc_client/
ADD --checksum=sha256:447a74830162b91cb92b0a636f02c0b3e668d835e2a4496f560e31e2b48e5c71 \
    ${OVSTREAM_CLIENT}/omniverse-webrtc-streaming-library.js /opt/ovstream/webrtc_client/
RUN chmod -R a+rX /opt/ovstream && mkdir -p /opt/suturebot-metadata/third_party/newton-solver-suturebot \
    && cp pyproject.toml uv.lock /opt/suturebot-metadata/ \
    && cp third_party/newton-solver-suturebot/pyproject.toml /opt/suturebot-metadata/third_party/newton-solver-suturebot/
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/suturebot-entrypoint
# The task's shortcut, from the checkout that a run mounts at /workspace: `suturebot train`, `suturebot play` ...
RUN ln -s /workspace/docker/suturebot /usr/local/bin/suturebot

ENV UV_NO_SYNC=1 \
    SUTUREBOT_STREAM_CLIENT=/opt/ovstream/webrtc_client \
    XDG_CACHE_HOME=/cache \
    UV_CACHE_DIR=/cache/uv \
    WARP_CACHE_PATH=/cache/warp \
    CUDA_CACHE_PATH=/cache/cuda \
    MPLCONFIGDIR=/cache/matplotlib \
    HOME=/cache/home \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
ENTRYPOINT ["suturebot-entrypoint"]
CMD ["bash"]
