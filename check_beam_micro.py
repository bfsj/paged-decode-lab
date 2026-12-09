"""Reconstruct the two-factor, single-layer timing contrasts from archived trials."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ARMS = (("private", 1), ("shared", 1), ("private", 4), ("shared", 4))
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def load_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distribution(values):
    return dict(rounds=values, median=median(values), min=min(values), max=max(values),
                positive=sum(t > 0 for t in values))


def check(root):
    monitor = json.loads((root / "monitor-result.json").read_bytes())
    env = json.loads((root / "environment.json").read_bytes())
    require(monitor["ok"] and monitor["exit"] == 0 and monitor["uuid"] == env["uuid"], "monitor failed")
    require((env["dtype"], env["q_heads"], env["kv_heads"], env["head_dim"]) ==
            ("bfloat16", 32, 8, 128), "unexpected model geometry")
    samples = load_lines(root / "gpu.jsonl")
    baseline = [s for s in samples if s["phase"] == "baseline"]
    require(len(baseline) == 15 and all(int(s["card"]["utilization.gpu"]) == 0 for s in baseline),
            "baseline incomplete or busy")
    require(all(s["card"]["uuid"] == monitor["uuid"] and not s["external"] for s in samples),
            "extra GPU compute load")
    require(all(p["ours"] and p["group"] == monitor["process_group"] for s in samples
                for p in s["processes"]), "unattributed process")
    run_samples = [s for s in samples if s["phase"] == "run"]
    checks = json.loads((root / "correctness.json").read_bytes())
    timers = load_lines(root / "timing.jsonl")
    movers = load_lines(root / "movement.jsonl")
    require(len(checks) == 6 and len(timers) == 192 and len(movers) == 96, "incomplete grid")
    timing_bounds = [row[side] for row in timers + movers for side in ("start", "end")]
    require(min(timing_bounds) >= baseline[-1]["end"] and max(timing_bounds) <= monitor["end"], "clock window")
    for row in timers + movers:
        require(row["start"] < row["end"] and math.isfinite(row["us_per_call"]) and row["us_per_call"] > 0,
                "bad timing")
    shapes = {}
    for width in (8, 32):
        for length in (256, 1024, 2048):
            key = f"W{width}-P{length}"
            matches = lambda r: (r["width"], r["length"]) == (width, length)
            correct, = filter(matches, checks)
            prefix_bytes = length * 2 * 8 * 128 * 2
            require(correct["shared_prefix_bytes"] == prefix_bytes and
                    correct["private_prefix_bytes"] == width * prefix_bytes, "physical prefix footprint")
            require(correct["suffix_length"] == 3 and correct["suffix_capacity_bytes"] == width * 4 * 4096,
                    "unexpected suffix size")
            groups = [f"{layout}-{n}" for layout, n in ARMS]
            require(set(correct["paths"]) == set(groups) and all(v["passed"] and math.isfinite(v["max_abs"])
                    for v in correct["paths"].values()) and all(correct[f"same_bits_shared_private_group{n}"]
                    for n in (1,4)), "numerical check failed")
            trace = correct["parent_trace"]
            require(len(trace) == 3 and all(len(p) == width and len(set(p)) == width - 1
                    and all(0 <= i < width for i in p) for p in trace), "invalid parent trace")
            by_round = [sorted((r for r in timers if matches(r) and r["trial"] == trial), key=lambda r:r["position"])
                        for trial in range(1,9)]
            values = {name: [] for name in groups}
            for trial, trial_rows in enumerate(by_round):
                require([(r["layout"],r["group"]) for r in trial_rows] == [ARMS[i] for i in ORDERS[trial % 4]]
                        and [r["position"] for r in trial_rows] == [1,2,3,4]
                        and all(r["calls"] == 256 for r in trial_rows), "timing order or call count")
                for r in trial_rows:
                    values[f"{r['layout']}-{r['group']}"].append(r["us_per_call"])
            p1, s1, p4, s4 = (values[k] for k in groups)
            diffs = {"share_at_1": [p-s for p,s in zip(p1,s1)], "share_at_4": [p-s for p,s in zip(p4,s4)],
                     "group_at_private": [a-b for a,b in zip(p1,p4)], "group_at_shared": [a-b for a,b in zip(s1,s4)],
                     "combined": [a-b for a,b in zip(p1,s4)],
                     "interaction": [(c-d)-(a-b) for a,b,c,d in zip(p1,s1,p4,s4)]}
            movement = {}
            for operation in ("private_prefix_copy", "suffix_updates_and_reorders"):
                rows = sorted((r for r in movers if matches(r) and r["operation"] == operation), key=lambda r:r["trial"])
                require([r["trial"] for r in rows] == list(range(1,9)) and all(r["calls"]==32 for r in rows),
                        "movement timing grid")
                movement[operation] = distribution([r["us_per_call"] for r in rows])
            shapes[key] = dict(arms={k: distribution(v) for k,v in values.items()},
                               contrasts={k: distribution(v) for k,v in diffs.items()}, movement=movement,
                               private_prefix_bytes=width*prefix_bytes, shared_prefix_bytes=prefix_bytes)
    return dict(unit="microseconds", positive_contrast="faster after changing the factor",
                timestamp="Unix wall start/end bracket CUDA event timing; Graph steady state",
                baseline_samples=len(baseline), run_samples=len(run_samples),
                maximum_poll_gap_s=max(b["start"]-a["start"] for a,b in zip(samples,samples[1:])),
                bounds_s=[min(timing_bounds),max(timing_bounds)], shapes=shapes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    dest = args.directory / "summary.json"
    data = check(args.directory)
    if args.write:
        dest.write_bytes((json.dumps(data, indent=2)+"\n").encode())
    else:
        require(data == json.loads(dest.read_bytes()), "summary differs from reconstruction")
        for line in (args.directory / "raw.sha256").read_text().splitlines():
            digest, file = line.split(maxsplit=1)
            require(hashlib.sha256((args.directory / file).read_bytes()).hexdigest() == digest,
                    f"raw evidence changed: {file}")
        print("OK  24 BF16 attention checks, 192 paired timings, 96 movement timings and raw fingerprints")
