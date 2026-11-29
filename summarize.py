"""Verify archived measurements and export a long-form CSV and throughput curves."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


METHODS = {"flash_dense":"Flash dense (resident)", "flash_paged":"Flash paged",
           "triton_serial":"Triton paged, serial", "triton_split":"Triton paged, split",
           "gather_flash_dense":"Gather + Flash dense"}
COLORS = ["#34495e","#147b69","#e08423","#335cce","#aa4a6c"]


def check_monitor(folder):
    samples = [json.loads(line) for line in (folder/"gpu.jsonl").read_text().splitlines()]
    meta = json.loads((folder/"monitor-result.json").read_text())
    if not meta["ok"] or meta["exit"] or len(samples) <= 15:
        raise ValueError("incomplete monitored run")
    for i,s in enumerate(samples):
        if s["external"] or s["card"]["uuid"] != meta["uuid"]:
            raise ValueError("external process or GPU changed")
        if i < 15 and (s["phase"] != "baseline" or int(s["card"]["utilization.gpu"]) or s["processes"]):
            raise ValueError("busy idle baseline")
        if i >= 15 and (s["phase"] != "run" or any(
                not p["ours"] or (p["group"] != meta["process_group"] and
                                  meta["process_group"] not in p.get("ancestry", []))
                for p in s["processes"])):
            raise ValueError("process group attribution failed")
    return samples


def summarize(folder):
    micro = folder/"micro"
    samples = check_monitor(micro)
    checks = json.loads((micro/"correctness.json").read_text())
    if len(checks) != 8 or any(set(r["errors"]) != set(METHODS) or
                               not all(e["passed"] and math.isfinite(e["max_abs"])
                                       for e in r["errors"].values()) for r in checks):
        raise ValueError("missing or failed reference sample")
    groups = defaultdict(dict)
    for line in (micro/"timing.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["batch"], r["max_context"], r["name"]
        if r["name"] not in METHODS or r["trial"] in groups[key] or r["calls"] != 512:
            raise ValueError("unexpected method, duplicate trial or wrong iteration count")
        if not (samples[14]["end"] < r["start"] <= r["end"] < samples[-1]["end"]):
            raise ValueError("timing escaped the monitored interval")
        if not (r["us_per_call"] > 0 and math.isfinite(r["us_per_call"])):
            raise ValueError("invalid GPU time")
        groups[key][r["trial"]] = r["us_per_call"]
    expected = {(b,c,n) for b in (1,4,16) for c in (128,512,1024,2048) for n in METHODS}
    if set(groups) != expected or any(set(v) != set(range(1,9)) for v in groups.values()):
        raise ValueError("incomplete measurement grid")
    rows = []
    for (batch, context, name), trials in sorted(groups.items()):
        values = list(trials.values())
        rows.append(dict(batch=batch, max_context=context, method=name, us_median=median(values),
                         us_min=min(values), us_max=max(values),
                         tokens_s=batch*1e6/median(values)))
    with (folder/"summary.csv").open("w",newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    return rows


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,4.7),sharey=True)
    for ax, batch in zip(axes, (1,4,16)):
        for (name,label), color in zip(METHODS.items(), COLORS):
            subset = [r for r in rows if r["method"] == name and r["batch"] == batch]
            x = [r["max_context"] for r in subset]
            ax.plot(x, [r["tokens_s"]/1e3 for r in subset], "o-", color=color,
                    label=label, linewidth=1.5, markersize=4)
            ax.fill_between(x, [batch*1000/r["us_max"] for r in subset],
                            [batch*1000/r["us_min"] for r in subset],color=color,alpha=.12)
        ax.set_title(f"Batch {batch}")
        ax.set_xlabel("Longest context (tokens)")
        ax.set_xscale("log",base=2)
        ax.set_xticks([128,512,1024,2048], ["128","512","1k","2k"])
        ax.grid(alpha=.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Single-layer decode (thousand tokens/s)")
    fig.suptitle("RTX 4090  ·  BF16 grouped-query attention  ·  32 Q / 8 KV heads")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=[0,.14,1,.94])
    fig.savefig(output,dpi=150,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--plot",action="store_true")
    args = p.parse_args()
    rows = summarize(args.folder)
    if args.plot:
        plot(rows,args.folder/"throughput.png")
    print(f"Verified {len(rows)} shape/method pairs, eight trials each.")
