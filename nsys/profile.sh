#!/usr/bin/env bash
# Profiles the needle-insertion task with Nsight Systems: nsys/profile_task.py, with the functions of
# nsys/functions.json annotated and the kernels inside the solver's CUDA graphs resolved. The capture, its log and
# its reports go to nsys/results/<date-time>/; the per-function summary is printed.
#
#     nsys/profile.sh [profile_task.py options]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
results=nsys/results/$(date +%Y-%m-%d-%H%M%S)
mkdir -p "$results"
nsys profile --trace=cuda-sw,nvtx --cuda-graph-trace=node --python-functions-trace=nsys/functions.json \
    --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none \
    --output "$results/capture" python nsys/profile_task.py "$@" 2>&1 | tee "$results/capture.log"
nsys stats --report nvtx_sum --format column:colmax=0 "$results/capture.nsys-rep"
nsys stats --report nvtx_sum --report nvtx_gpu_proj_sum --report cuda_gpu_kern_sum --report cuda_api_sum \
    --format csv --output "$results/stats" "$results/capture.nsys-rep" > "$results/stats.log" 2>&1
