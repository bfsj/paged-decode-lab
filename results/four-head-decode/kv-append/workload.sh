#!/usr/bin/env bash
set -eu
root=$1
py=$2
model=$3
mkdir operator
case "${STAGES:-all}" in
  all)
    "$py" -Bs "$root/kernel_checks.py" correctness --out operator
    "$py" -Bs "$root/study_end.py" --model "$model" --prompts "$root/independent-prompts.json"
    "$py" -Bs "$root/kernel_checks.py" micro --out operator
    ;;
  operator) "$py" -Bs "$root/kernel_checks.py" all --out operator ;;
  model) "$py" -Bs "$root/study_end.py" --model "$model" --prompts "$root/independent-prompts.json" ;;
  *) exit 2 ;;
esac
