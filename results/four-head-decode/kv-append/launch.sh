#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
dest=${1:?Use a new attempt directory}
device=${2:?Set the physical 4090 index}
py=${PYTHON_BIN:-/home/optics/miniforge3/envs/JD_Pro/bin/python}
model=${MODEL:-/data/optics/JD/SN/models/Qwen3-4B}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root:$root/frozen:$root/frozen/upstream"
mkdir "$dest"
cd "$dest"
"$py" -Bs "$root/frozen/profile_watch.py" --device "$device" -- \
    bash "$root/workload.sh" "$root" "$py" "$model" > run.log 2>&1
