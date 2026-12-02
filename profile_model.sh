#!/usr/bin/env bash
set -eu
: "${PYTHON_BIN:?Set PYTHON_BIN to the CUDA Python interpreter}"
: "${MODEL:?Set MODEL to the local Qwen3-4B path}"
src="$(cd "$(dirname "$0")" && pwd)"
"$PYTHON_BIN" -B "$src/model_probe.py" --model "$MODEL"
"$PYTHON_BIN" -B "$src/profile_ops.py"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --output=decode "$PYTHON_BIN" -B "$src/benchmark.py" --profile-only
nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv decode.nsys-rep > kernel-summary.csv
nsys stats --report nvtx_gpu_proj_sum --format csv decode.nsys-rep > range-summary.csv
nsys stats --report nvtx_kern_sum:base --format csv decode.nsys-rep > range-kernels.csv
