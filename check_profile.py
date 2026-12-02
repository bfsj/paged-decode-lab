"""Validate saved model positions and extract GPU kernel timings from Chrome traces."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

from summarize import METHODS, check_monitor


def model_summary(folder):
    rows = json.loads((folder/"model.json").read_text())["output_positions"]
    positions = {(r["prompt_size"], r["step"]) for r in rows}
    if len(rows) != 32 or positions != {(size,i) for size in (31,255,256,511) for i in range(1,9)}:
        raise ValueError("unexpected Qwen3 probe coverage")
    for r in rows:
        if (r["triton_calls"] != 36 or r["context"] != r["prompt_size"]+r["step"]
                or not r["layer0"]["passed"] or len(r["fixed_history_sha256"]) != 64
                or not math.isfinite(r["flash_triton_logit_cosine"])):
            raise ValueError("invalid model observation")
    return dict(positions=len(rows), triton_layers=sum(r["triton_calls"] for r in rows),
                triton_flash_matches=sum(r["triton_argmax"] == r["flash_argmax"] for r in rows),
                triton_full_matches=sum(r["triton_argmax"] == r["full_argmax"] for r in rows),
                flash_full_matches=sum(r["flash_argmax"] == r["full_argmax"] for r in rows),
                max_layer0_abs=max(r["layer0"]["max_abs"] for r in rows),
                min_logit_cosine=min(r["flash_triton_logit_cosine"] for r in rows))


def kineto_summary(folder):
    report = {}
    for name in METHODS:
        with gzip.open(folder/f"trace-{name}.json.gz", "rt", encoding="utf8") as f:
            events = json.load(f)["traceEvents"]
        ranges = [e for e in events if e.get("name") == name and e.get("ph") == "X"
                  and e.get("cat") == "user_annotation"]
        device_kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
        if len(ranges) != 1 or not device_kernels:
            raise ValueError(f"missing range or device activity for {name}")
        if any(not(math.isfinite(e["dur"]) and e["dur"] > 0) for e in device_kernels):
            raise ValueError(f"invalid GPU duration for {name}")
        by_kernel = defaultdict(list)
        for e in device_kernels:
            by_kernel[e["name"]].append(e["dur"])
        if any(len(times) % 24 for times in by_kernel.values()):
            raise ValueError(f"unexpected kernel count for 24 calls to {name}")
        report[name] = dict(calls=24,kernels=len(device_kernels),
                            gpu_kernel_sum_per_call_us=sum(e["dur"] for e in device_kernels)/24,
                            by_kernel={k:dict(count=len(ds),median_us=median(ds),total_us=sum(ds))
                                       for k,ds in by_kernel.items()})
    return report


def nsight_summary(folder, kineto):
    # Each labelled region synchronizes before closing, so every kernel for
    # that method starts and finishes inside its NVTX time range.
    db = sqlite3.connect((folder/"decode.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        grouped = db.execute("""
            SELECT n.text, count(*), sum(k.end-k.start) FROM NVTX_EVENTS n
            JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.start >= n.start AND k.end <= n.end
            GROUP BY n.text
        """).fetchall()
        total, = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    finally:
        db.close()
    lines = (folder/"range-kernels.csv").read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("NVTX Range,"))
    csv_stats = defaultdict(dict)
    for r in csv.DictReader(lines[header:]):
        csv_stats[r["NVTX Range"]][r["Kernel Name"]] = {
            "count": int(r["Kern Inst"]), "total_ns": int(r["Total Time (ns)"])}
    if {r[0] for r in grouped} != set(METHODS) or sum(r[1] for r in grouped) != total:
        raise ValueError("unattributed or missing Nsight ranges")
    stats = {}
    for name,count,ns in grouped:
        ops = csv_stats[name]
        if (count != kineto[name]["kernels"] or sum(r["count"] for r in ops.values()) != count
                or sum(r["total_ns"] for r in ops.values()) != ns):
            raise ValueError(f"Nsight SQLite, kernel report and Kineto counts disagree for {name}")
        stats[name] = dict(calls=24, kernels=count, gpu_kernel_sum_per_call_us=ns/24000,
                           by_kernel=ops)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args = p.parse_args()
    samples = check_monitor(args.folder)
    kineto = kineto_summary(args.folder)
    result = dict(model=model_summary(args.folder), kineto=kineto,
                  nsight=nsight_summary(args.folder, kineto),
                  monitor_samples=len(samples),
                  max_sample_gap_s=max(b["start"]-a["start"] for a,b in zip(samples,samples[1:])))
    (args.folder/"verified.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result["model"]))
    for mode, trace in result["nsight"].items():
        print(mode, trace["kernels"], round(trace["gpu_kernel_sum_per_call_us"], 3))


if __name__ == "__main__":
    main()
