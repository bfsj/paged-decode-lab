"""Validate long-prompt beam-search measurements and reconstruct paired estimates."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


ARMS = ("private1", "shared1", "private4", "shared4")
ORDERS = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))
METRICS = ("e2e_ms", "root_ms", "layout_ms", "search_decode_ms")
PAIRS = {"saving_shared_g1":("private1","shared1"), "saving_shared_g4":("private4","shared4"),
         "cost_g4_private":("private4","private1"), "cost_g4_shared":("shared4","shared1"),
         "saving_combined":("private1","shared4")}


def require(value, message):
    if not value:
        raise ValueError(message)


def band(values):
    return dict(median=median(values), min=min(values), max=max(values), rounds=values)


def tree_comparison(tree, reference):
    levels = []
    first = None
    for i, ((parents, tokens, scores), (rp, rt, rs)) in enumerate(zip(tree, reference, strict=True)):
        equal = sum(p == q and t == u for p,q,t,u in zip(parents,rp,tokens,rt,strict=True))
        levels.append(dict(exact_ranks=equal, width=len(parents),
                           max_rank_score_diff=max(abs(x-y) for x,y in zip(scores,rs,strict=True))))
        if first is None and equal != len(parents):
            first = i + 1
    return dict(first_divergent_level=first, levels=levels)


def paired_metrics(trials):
    by_arm = {arm:{metric:band([r[metric] for r in trials[arm]]) for metric in METRICS}
              for arm in ARMS}
    deltas = {}
    for name,(a,b) in PAIRS.items():
        deltas[name] = {k:band([x-y for x,y in zip(by_arm[a][k]["rounds"],by_arm[b][k]["rounds"])])
                        for k in METRICS}
    deltas["interaction_saving_shared_g4_minus_g1"] = {k:band([
            x-y for x,y in zip(deltas["saving_shared_g4"][k]["rounds"],deltas["saving_shared_g1"][k]["rounds"])])
            for k in METRICS}
    return by_arm, deltas


def check_fixed_timing(model_root, ref, initial):
    root = model_root / "fixed-timing"
    info = json.loads((root/"fixed-environment.json").read_bytes())
    monitor = json.loads((root/"monitor-result.json").read_bytes())
    samples = [json.loads(s) for s in (root/"gpu.jsonl").read_bytes().splitlines()]
    baseline = [s for s in samples if s["phase"] == "baseline"]
    require(monitor["ok"] and monitor["uuid"] == initial["mask"] and len(baseline) >= 15 and
            all(s["card"]["uuid"] == initial["mask"] and not s["external"] for s in samples) and
            all(int(s["card"]["utilization.gpu"]) == 0 for s in baseline), "fixed timing monitor")
    require(info["gold_tree"] == ref["tree"] and
            info["prior_measurements_sha256"] == sha256((model_root/"search.jsonl").read_bytes()).hexdigest()
            and all(info["source_sha256"][k] == v for k,v in initial["source_sha256"].items()),
            "fixed timing does not replay the original instrumentation/reference")
    rows = [json.loads(s) for s in (root/"fixed-timing.jsonl").read_bytes().splitlines()]
    formal = [r for r in rows if r["phase"] == "fixed_timed"]
    require(len(rows) == 36 and len(formal) == 32 and [r["arm"] for r in formal] ==
            [ARMS[k] for t in range(8) for k in ORDERS[t%4]], "fixed timing grid")
    for r in rows:
        require(r["width"] == 32 and r["prompt_tokens"] == 2048 and r["paths"] is None and
                r["layer_calls"] == 108 and len(r["gold_candidate_max_score_error"]) == 4 and
                monitor["start"] <= r["start"] < r["end"] <= monitor["end"] and
                all(math.isfinite(r[k]) and r[k] > 0 for k in METRICS), "incomplete fixed run")
    per_arm = {a:[r for r in formal if r["arm"] == a] for a in ARMS}
    for arm, trials in per_arm.items():
        require([r["trial"] for r in trials] == list(range(1,9)), "incomplete fixed trials")
    metrics, paired = paired_metrics(per_arm)
    return dict(arms=metrics, paired=paired, baseline_samples=len(baseline),gpu_samples=len(samples),
                predicted_vs_forced={
                    a:[tree_comparison(r["tree"],ref["tree"]) for r in trials] for a,trials in per_arm.items()})


def check(root):
    env = json.loads((root/"environment.json").read_bytes())
    require(env["model"] == "Qwen3-4B" and env["dtype"] == "torch.bfloat16" and
            env["fixed_search_depth"] == 4 and env["eos_ignored"], "model or search changed")
    monitor = json.loads((root/"monitor-result.json").read_bytes())
    samples = [json.loads(s) for s in (root/"gpu.jsonl").read_bytes().splitlines()]
    baseline = [s for s in samples if s["phase"] == "baseline"]
    require(monitor["ok"] and monitor["uuid"] == env["mask"] and len(baseline) >= 15 and
            all(s["card"]["uuid"] == env["mask"] and not s["external"] for s in samples) and
            all(int(s["card"]["utilization.gpu"]) == 0 for s in baseline), "GPU monitoring")
    rows = [json.loads(s) for s in (root/"search.jsonl").read_bytes().splitlines()]
    report = {}
    for size in (1024,2048):
        require(len(env["prompts"][str(size)]) == size, "wrong prompt length")
        for width in (8,32):
            cases = [r for r in rows if (r["width"],r["prompt_tokens"]) == (width,size)]
            require(len(cases) == 41, "incomplete shape")
            indexed = {(r["arm"],r["phase"],r["trial"]):r for r in cases}
            require(len(indexed) == len(cases), "duplicate arm")
            ref = indexed["flash_reference","reference",0]
            expected_order = [ARMS[k] for t in range(8) for k in ORDERS[t%4]]
            require([r["arm"] for r in cases if r["phase"]=="free"] == expected_order, "rotation")
            for row in cases:
                require(row["layer_calls"] == 108 and len(row["tree"]) == 4 and
                        all(math.isfinite(row[k]) and row[k] > 0 for k in METRICS), "missing work/timing")
                require(monitor["start"] <= row["start"] < row["end"] <= monitor["end"], "timing outside window")
                physical = width if row["arm"].startswith("private") else 1
                require(row["prefix_bytes"] == 2*36*size*8*128*2*physical, "prefix allocation")
                require(row["suffix_capacity_bytes"] == 2*36*width*3*8*128*2, "suffix allocation")
                paths = [[]]
                for parents,tokens,scores in row["tree"]:
                    require(len(parents) == len(tokens) == len(scores) == width and
                            all(0 <= i < len(paths) for i in parents) and
                            all(0 <= t and type(t) is int for t in tokens) and
                            all(math.isfinite(v) for v in scores) and scores == sorted(scores,reverse=True),
                            "bad ancestry/scores")
                    paths = [paths[p]+[t] for p,t in zip(parents,tokens,strict=True)]
                if row["phase"] == "fixed":
                    require(row["paths"] is None and len(row["gold_candidate_max_score_error"]) == 4 and
                            all(math.isfinite(e) and e >= 0 for e in row["gold_candidate_max_score_error"]),
                            "fixed-history evidence")
                else:
                    require(row["paths"] == paths, "path reconstruction")
            per_arm = {}
            free = {}
            fixed = {}
            for arm in ARMS:
                trials = [indexed[arm,"free",t] for t in range(1,9)]
                per_arm[arm] = trials
                free[arm] = [dict(**tree_comparison(r["tree"],ref["tree"]),
                                 final_matched_paths=sum(a == b for a,b in zip(r["paths"],ref["paths"])),
                                 final_set_intersection=len(set(map(tuple,r["paths"])) & set(map(tuple,ref["paths"]))))
                             for r in trials]
                diagnostic = indexed[arm,"fixed",0]
                fixed[arm] = dict(**tree_comparison(diagnostic["tree"],ref["tree"]),
                                  reference_candidate_max_score_errors=diagnostic["gold_candidate_max_score_error"])
            by_arm, deltas = paired_metrics(per_arm)
            same_layout = {}
            for name, (a,b) in PAIRS.items():
                comparisons = []
                for trial in range(1, 9):
                    left = indexed[a, "free", trial]
                    right = indexed[b, "free", trial]
                    if name in ("saving_shared_g1", "saving_shared_g4"):
                        require(left["tree"] == right["tree"], "prefix layout changed candidates or scores")
                    comparison = tree_comparison(left["tree"], right["tree"])
                    comparison["final_matched_paths"] = sum(
                        x == y for x, y in zip(left["paths"], right["paths"], strict=True))
                    comparison["final_set_intersection"] = len(
                        set(map(tuple, left["paths"])) & set(map(tuple, right["paths"])))
                    comparisons.append(comparison)
                same_layout[name] = comparisons
            report[f"{size}x{width}"] = dict(arms=by_arm, paired=deltas, fixed_vs_flash=fixed,
                                             free_vs_flash=free, free_arm_comparisons=same_layout)
    require(len(rows) == 164, "unexpected cases")
    primary_ref, = (r for r in rows if (r["width"], r["prompt_tokens"], r["phase"]) == (32,2048,"reference"))
    return dict(shapes=report, primary_fixed_timing=check_fixed_timing(root,primary_ref,env),
                rows=len(rows), baseline_samples=len(baseline), gpu_samples=len(samples),
                max_sample_gap_s=max(y["start"]-x["start"] for x,y in zip(samples,samples[1:])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    root = args.directory
    summary = check(root)
    out = root/"summary.json"
    if args.write:
        out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    else:
        require(summary == json.loads(out.read_bytes()), "summary mismatch")
        print("OK: 4 shapes x 4 arms x 8 timed searches plus reference/fixed/warmup checks")
