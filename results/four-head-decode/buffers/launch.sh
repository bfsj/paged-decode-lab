#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:?Select timed or profile}
dest=${2:?Supply a fresh output directory}
device=${DEVICE:-0}
py=${PYTHON_BIN:-/home/optics/miniforge3/envs/JD_Pro/bin/python}
model=${MODEL:-/data/optics/JD/SN/models/Qwen3-4B}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root/frozen:$root/frozen/upstream"
mkdir "$dest"
cd "$dest"
watch=("$py" -Bs "$root/frozen/profile_watch.py" --device "$device" --)
study=("$py" -Bs "$root/run_study.py" --model "$model")
case "$mode" in
  timed)
    "${watch[@]}" "${study[@]}"
    ;;
  profile)
    prompts=${3:?Supply the absolute path to independent-prompts.json from the timed run}
    "${watch[@]}" nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --output=decode \
        "${study[@]}" --profile-only --prompts "$prompts"
    nsys export --type sqlite --output=decode.sqlite decode.nsys-rep
    ;;
  *)
    echo "Unknown mode: $mode" >&2
    exit 2
    ;;
esac
