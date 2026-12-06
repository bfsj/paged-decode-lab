"""Read an Nsight Systems SQLite export for the separate, instrumented decode window."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sqlite3
from statistics import median


ARMS = ("flash", "dot", "reuse")
TAGS = re.compile(r"(attn|step):(flash|dot|reuse):(\d+)(?::(\d+))?")
GROUPS = {
    "flash": ("flash_fwd_splitkv_kernel", "flash_fwd_splitkv_combine_kernel"),
    "dot": ("_dot4", "_merge"),
    "reuse": ("_dot4", "_merge"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def covered_ns(intervals):
    total = 0
    previous_end = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(previous_end, start))
        previous_end = max(previous_end, end)
    return total


def interval_metrics(events):
    if not events:
        return {"count": 0, "sum_ns": 0, "active_ns": 0, "span_ns": 0}
    intervals = [(e["start"], e["end"]) for e in events]
    return {
        "count": len(intervals),
        "sum_ns": sum(end-start for start, end in intervals),
        "active_ns": covered_ns(intervals),
        "span_ns": max(end for _, end in intervals) - min(start for start, _ in intervals),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(db, expected_steps):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    tags = {}
    for label, start, end, thread in db.execute("""
        SELECT coalesce(n.text,s.value),n.start,n.end,n.globalTid FROM NVTX_EVENTS n
        LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end IS NOT NULL
    """):
        match = TAGS.fullmatch(label or "")
        if not match:
            continue
        kind, arm, number, layer = match.groups()
        require((kind == "step") == (layer is None), ("malformed label", label))
        key = (arm, int(number), int(layer) if layer is not None else -1)
        require(end > start and key not in tags, ("duplicate/empty range", key))
        tags[key] = start, end, thread
    expected = {(arm,step,layer) for arm in ARMS for step in range(expected_steps)
                for layer in range(-1,36)}
    require(set(tags) == expected, ("unexpected ranges", sorted(expected-set(tags))[:8],
                                    sorted(set(tags)-expected)[:8]))

    # Kernels are asynchronous. Attribute by the CUDA API call that submitted the
    # kernel *on the tagged thread*, even when its device start is past NVTX pop.
    by_corr = defaultdict(list)
    for k in db.execute("""
        SELECT k.rowid AS kid,k.start,k.end,k.globalPid,k.correlationId,k.deviceId,
               k.streamId,s.value AS name FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
    """):
        by_corr[k["globalPid"], k["correlationId"]].append(k)
    apis = defaultdict(list)
    for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if name not in tables:
            continue
        for api in db.execute(f"""
            SELECT a.start,a.end,a.globalTid,a.correlationId,s.value AS name
            FROM {name} a JOIN StringIds s ON a.nameId=s.id
        """):
            apis[api["globalTid"]].append(api)
    starts = {}
    for thread in apis:
        apis[thread].sort(key=lambda a:a["start"])
        starts[thread] = [a["start"] for a in apis[thread]]

    def events(tag):
        start, end, thread = tag
        gpu = {}
        launches = []
        all_apis = []
        for i in range(bisect_left(starts[thread],start), bisect_left(starts[thread],end)):
            api = apis[thread][i]
            if api["end"] > end:
                continue
            all_apis.append(api)
            # Nsight globalTid encodes the process in the upper bits; mask off
            # the 24 thread bits to avoid associating a different process's Id.
            ks = by_corr.get((thread & ~0xffffff, api["correlationId"]), ())
            if ks:
                launches.append(api)
                gpu.update((k["kid"],k) for k in ks)
        return list(gpu.values()), launches, all_apis

    layer_rows, step_rows = [], []
    for arm in ARMS:
        for step in range(expected_steps):
            start, end, thread = tags[arm,step,-1]
            kernels, _, _ = events((start, end, thread))
            step_metrics = interval_metrics(kernels)
            require(kernels and all(start <= k["start"] < k["end"] <= end for k in kernels),
                    ("step should wait for token readback",arm,step))
            attention_ids = set()
            layer_cpu = []
            components = Counter()
            for layer in range(36):
                lo, hi, lane = tags[arm,step,layer]
                require(start <= lo < hi <= end and lane == thread, ("bad layer range",arm,step,layer))
                selected, launches, all_apis = events((lo,hi,lane))
                counts = Counter(k["name"] for k in selected)
                main, merge = GROUPS[arm]
                require(counts[main]==1 and counts[merge]==1,
                        ("unexpected/missing attention kernel",arm,step,layer,dict(counts)))
                ids = {k["kid"] for k in selected}
                require(not attention_ids.intersection(ids), "kernel attributed to multiple layers")
                attention_ids.update(ids)
                main_ns = sum(k["end"]-k["start"] for k in selected if k["name"]==main)
                merge_ns = sum(k["end"]-k["start"] for k in selected if k["name"]==merge)
                measures = interval_metrics(selected)
                layer_cpu.append((lo,hi))
                components.update(main_ns=main_ns, merge_ns=merge_ns)
                layer_rows.append(dict(arm=arm,step=step,layer=layer,host_range_us=(hi-lo)/1000,
                    host_kernel_launch_apis_us=interval_metrics(launches)["active_ns"]/1000,
                    host_all_cuda_apis_us=interval_metrics(all_apis)["active_ns"]/1000,
                    main_us=main_ns/1000,merge_us=merge_ns/1000,
                    other_kernel_sum_us=(measures["sum_ns"]-main_ns-merge_ns)/1000,
                    gpu_kernel_count=len(selected),gpu_kernel_active_us=measures["active_ns"]/1000,
                    gpu_kernel_span_us=measures["span_ns"]/1000,
                    names=json.dumps(dict(counts),sort_keys=True)))
            all_ids = {k["kid"] for k in kernels}
            require(attention_ids < all_ids, ("step missing non-attention kernels",arm,step))
            step_rows.append(dict(arm=arm,step=step,host_step_ms=(end-start)/1e6,
                attention_host_ranges_ms=covered_ns(layer_cpu)/1e6,
                attention_main_ms=components["main_ns"]/1e6,attention_merge_ms=components["merge_ns"]/1e6,
                step_kernel_count=len(kernels),attention_kernel_count=len(attention_ids),
                step_kernel_active_ms=step_metrics["active_ns"]/1e6,
                step_kernel_sum_ms=step_metrics["sum_ns"]/1e6))
    return layer_rows, step_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, help="directory for two CSVs and summary.json")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    root = args.output or args.database.parent
    with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        layers,steps = export(db,args.steps)
    root.mkdir(parents=True,exist_ok=True)
    write_csv(root/"profile-layers.csv",layers)
    write_csv(root/"profile-steps.csv",steps)
    report = {}
    for arm in ARMS:
        group = {}
        for granularity, rows in (("layer",layers),("step",steps)):
            selected = [row for row in rows if row["arm"] == arm]
            group[granularity] = {key:median(row[key] for row in selected) for key in selected[0]
                                  if key.endswith(("_ms","_us"))}
            group[granularity]["windows"] = len(selected)
        report[arm] = group
    (root/"profile-summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
