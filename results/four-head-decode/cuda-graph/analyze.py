"""Audit the four-arm, batch-4 eager/graph study from its CPU-readable records."""
import argparse
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
from statistics import median


ARMS = ("flash_eager", "flash_graph", "reuse_eager", "reuse_graph")
LENGTHS = [1024, 987, 950, 913]
BATCH = 4
STEPS = 64
TRIALS = range(1, 9)
SEEDS = (239, 613)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def document(root, name):
    return json.loads((root / name).read_text(encoding="utf-8-sig"))


def lines(root, name):
    return [json.loads(line) for line in
            (root / name).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def stats(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def differences(current, reference):
    return [next((i for i, (x, y) in enumerate(zip(seq, ref)) if x != y), None)
            for seq, ref in zip(current, reference)]


def monitor(root, env, records):
    result = document(root, "monitor-result.json")
    samples = lines(root, "gpu.jsonl")
    idle = [s for s in samples if s["phase"] == "baseline"]
    active = [s for s in samples if s["phase"] == "run"]
    require(result["ok"] and result["exit"] == 0 and len(idle) == 15 and active
            and samples == idle + active, "incomplete baseline or monitored window")
    uuid = result["uuid"]
    require(env["mask"] == uuid and all(s["card"]["uuid"] == uuid for s in samples),
            "monitored UUID and model UUID differ")
    require(all(s["external"] is False and all(p["ours"] for p in s["processes"])
                for s in samples), "unattributed process on the monitored GPU")
    require(all(int(s["card"]["utilization.gpu"]) == 0 and not s["processes"] for s in idle),
            "failed idle gate")
    gaps = [b["start"] - a["start"] for a, b in zip(samples, samples[1:])]
    require(min(gaps) > 0, "nonmonotonic monitor samples")
    require(all(result["start"] <= r["start_unix"] < r["end_unix"] <= result["end"]
                for r in records), "measured row outside guarded window")
    return {"gpu_uuid": uuid, "device": result["device"], "idle_samples": len(idle),
            "run_samples": len(active), "max_sample_gap_s": max(gaps),
            "run_samples_observing_own_process": sum(bool(s["processes"]) for s in active),
            "external_process_samples": 0}


def check_row(row, pages):
    arm = row["arm"]
    replaying = arm.endswith("_graph")
    require(arm in ARMS and row["batch"] == BATCH and row["steps"] == STEPS,
            "wrong arm, batch, or step count")
    require(row["graph_replays"] == (STEPS if replaying else 0) and
            row["eager_layer_calls"] == (0 if replaying else STEPS*36),
            f"incorrect graph replay or eager layer count for {arm}")
    require(row["pages"] == pages, f"physical pages differ for {arm}")
    offsets = row["decode_t_ns"]
    require(len(offsets) == STEPS and all(a < b for a, b in zip([0] + offsets, offsets)),
            "decode timestamps missing or nonmonotonic")
    require(len(row["outputs"]) == BATCH and all(len(s) == STEPS+1 for s in row["outputs"]),
            "each output must have one prefill token plus 64 decode tokens")


def metrics(row):
    wall_ms = row["decode_t_ns"][-1] / 1e6
    return {"decode_ms": wall_ms, "batch_step_ms": wall_ms/STEPS,
            "tok_s": BATCH*STEPS*1000/wall_ms}


def fixed_history(row, pages):
    entries = row["audit"]
    require(len(entries) == STEPS, "missing fixed-history steps")
    require(len({p for table in pages for p in table}) == sum(map(len, pages)),
            "independent requests received shared/duplicate pages")
    ids, targets = [], []
    max_errors = []
    own_equal = 0
    own_total = 0
    own_max_errors = []
    for step, data in enumerate(entries, 1):
        lens = [length + step for length in LENGTHS]
        tables = [table[:(n + 255)//256] for n, table in zip(lens, pages)]
        require(data["step"] == step and data["context"] == lens and
                data["tables"] == tables and max(map(len, tables)) == 5,
                f"incorrect page table, length or fixed-history step {step}")
        require(len(data["ids"]) == len(data["ref_ids"]) == len(data["max_abs"]) == BATCH,
                "incomplete fixed-history top-1/logit audit")
        require(all(math.isfinite(x) for x in data["max_abs"]), "nonfinite error")
        ids.extend(data["ids"])
        targets.extend(data["ref_ids"])
        max_errors.extend(data["max_abs"])
        if "same_backend_reference" in data:
            own = data["same_backend_reference"]
            require(own["ids"] == data["ids"] and len(own["ref_ids"]) == BATCH,
                    "invalid own-backend audit")
            own_equal += sum(x == y for x, y in zip(own["ids"], own["ref_ids"]))
            own_total += BATCH
            require(len(own["max_abs"]) == BATCH and all(math.isfinite(x) for x in own["max_abs"]),
                    "invalid same-backend logit error")
            own_max_errors.extend(own["max_abs"])
    mismatches = [{"decode_step": i//BATCH+1, "request": i%BATCH, "actual": x, "reference": y}
                  for i, (x, y) in enumerate(zip(ids, targets)) if x != y]
    result = {"top1_equal": len(ids)-len(mismatches), "total": len(ids),
              "max_abs_logit_error": max(max_errors), "mismatches": mismatches}
    if own_total:
        require(own_total == BATCH*STEPS, "partial same-backend fixed-history audit")
        result["vs_own_eager"] = {"top1_equal": own_equal, "total": own_total,
                                  "max_abs_logit_error": max(own_max_errors)}
    return result, targets, ids


def compare_output(row, other):
    seqs, refs = row["outputs"], other["outputs"]
    matched = [sum(x == y for x, y in zip(s[1:], t[1:])) for s, t in zip(seqs, refs)]
    first = differences(seqs, refs)  # 0 = from prefill; 1..64 = timed decode steps
    return {"first_difference_index": first, "matched_decode_tokens_per_request": matched,
            "fully_equal_sequences": sum(i is None for i in first),
            "decode_tokens_equal": sum(matched), "decode_tokens_checked": BATCH * STEPS}


def four_arms(free):
    idx = {(r["trial"], r["arm"]): r for r in free}
    per_round = {n: {a: metrics(idx[n, a]) for a in ARMS} for n in TRIALS}
    keys = tuple(per_round[1][ARMS[0]])
    by_arm = {a: {k: stats([per_round[n][a][k] for n in TRIALS]) for k in keys} for a in ARMS}
    pairs = {}
    # The first member of an ordered pair is always the control.
    for control, treatment in itertools.combinations(ARMS, 2):
        paired = {}
        agreement = {}
        for n in TRIALS:
            old, new = per_round[n][control], per_round[n][treatment]
            paired[n] = {f"delta_{k}": new[k]-old[k] for k in keys}
            paired[n]["speedup"] = old["decode_ms"]/new["decode_ms"]
            paired[n]["throughput_change_pct"] = 100*(new["tok_s"]/old["tok_s"]-1)
            agreement[n] = compare_output(idx[n, treatment], idx[n, control])
        summary = {k: stats([v[k] for v in paired.values()]) for k in paired[1]}
        pairs[f"{treatment} vs {control}"] = {
            "per_round": paired, "summary": summary,
            "faster_rounds": sum(v["delta_decode_ms"] < 0 for v in paired.values()),
            "free_output_by_round": agreement}
    gap_change = {}
    for n, m in per_round.items():
        eager_gap = m["reuse_eager"]["batch_step_ms"] - m["flash_eager"]["batch_step_ms"]
        graph_gap = m["reuse_graph"]["batch_step_ms"] - m["flash_graph"]["batch_step_ms"]
        gap_change[n] = graph_gap - eager_gap
    return {"per_round": per_round, "by_arm": by_arm, "paired": pairs,
            "graph_minus_eager_change_in_reuse_minus_flash_step_ms":
                {"per_round": gap_change, "summary": stats(list(gap_change.values()))}}


def previous_window(path, old_rows, current, uuid):
    env = document(path, "environment.json")
    historical = {}
    for a in ("flash_eager", "reuse_eager"):
        rs = [r for r in old_rows if r["arm"] == a and r["phase"] == "free"]
        require(len(rs) == 8 and {r["trial"] for r in rs} == set(TRIALS), "incomplete historical data")
        ms = [metrics(r) for r in rs]
        summary = {k: stats([x[k] for x in ms]) for k in ms[0]}
        historical[a] = {"historical": summary, "current": current[a],
                         "difference_of_window_medians_tok_s": current[a]["tok_s"]["median"]
                         - summary["tok_s"]["median"]}
    return {"historical_uuid": env["mask"], "same_physical_gpu": env["mask"] == uuid,
            "independent_windows": historical}


def check_captures(reports, postflight, pages):
    require(len(reports) == 2 and {r["backend"] for r in reports} == {"flash", "reuse"},
            "expected separate Flash and reusable-dot captures")
    result = {}
    static_ptrs = set()
    graph_scratch = set()
    lengths = [n+1 for n in LENGTHS]
    tables = [p[:(n+255)//256] for n, p in zip(lengths, pages)]
    padded = [t+[-1]*(5-len(t)) for t in tables]
    slots = [t[-1]*256+(n-1)%256 for n, t in zip(lengths, tables)]
    require(reports[0]["kv_cache_ptr"] == reports[1]["kv_cache_ptr"] > 0,
            "captures used different physical KV tensors")
    for r in reports:
        require(r["table_width"] == 5 and r["buckets"] == [BATCH] and
                r["warm_layer_calls"] == r["capture_layer_calls"] == 36, "invalid capture scope")
        buffers = r["buffers"]
        require(set(buffers) >= {"input_ids", "positions", "context_lens", "slot_mapping",
                                 "outputs", "block_tables"}, "missing graph static tensors")
        require(buffers["block_tables"]["shape"] == [BATCH, 5], "captured page table is not 4x5")
        require(r["capture_lengths"] == lengths and r["capture_slots"] == slots
                and r["capture_pages"] == padded, "captured inputs do not describe the real first decode step")
        ptrs = {b["ptr"] for b in buffers.values()}
        require(len(ptrs) == len(buffers) and min(ptrs) > 0 and not ptrs & static_ptrs,
                "unexpected shared or empty graph static tensors")
        static_ptrs.update(ptrs)
        require(len(r["scratch"]) == int(r["backend"] == "reuse"),
                "reusable-dot scratch identity disagrees with captured backend")
        for entry in r["scratch"]:
            ptrs = set(entry["data_ptrs"])
            require(len(ptrs) == 4 and min(ptrs) > 0, "invalid graph scratch tensors")
            graph_scratch.update(ptrs)
        require(r["init_ms"] > 0 and r["capture_ms"] > 0, "invalid capture timing")
        result[r["backend"]] = {"buckets": r["buckets"], "table_width": r["table_width"],
                                "warm_layer_calls": r["warm_layer_calls"],
                                "capture_layer_calls": r["capture_layer_calls"],
                                "init_ms": r["init_ms"], "capture_ms": r["capture_ms"],
                                "before": r["before"], "after": r["after"],
                                "delta_live_allocated_bytes": r["after"]["allocated"]-r["before"]["allocated"],
                                "delta_reserved_bytes": r["after"]["reserved"]-r["before"]["reserved"]}
    expected_replays = (len(TRIALS)+len(SEEDS)+1)*STEPS   # formal + audit + warmup
    require(postflight["graph_pointers_verified"] is True and
            postflight["graph_replays"] == dict.fromkeys(("flash", "reuse"), expected_replays),
            "postflight replay total or graph pointer checks failed")
    eager_scratch = {p for b in postflight["eager_scratch"] for p in b["data_ptrs"]}
    require(len(eager_scratch) == len(graph_scratch) == 4 and not eager_scratch & graph_scratch
            and not static_ptrs & (eager_scratch | graph_scratch), "eager and graph buffers alias")
    return result


def analyze(root, previous, source_prompts):
    env = document(root, "environment.json")
    oldenv = document(previous, "environment.json")
    require(env["arms"] == list(ARMS) and env["steps"] == STEPS and env["page_seed"] == SEEDS[0]
            and env["page_table_width"] == 5 and env["actual_graph_table_width"] == 5 and
            env["batch"] == BATCH and env["page_size"] == 256 and env["gpu_pages"] == 24,
            "unexpected experiment configuration")
    for k in ("model_config_sha256", "nano_sha256", "packages", "dtype", "gpu"):
        require(env[k] == oldenv[k], f"historical configuration differs: {k}")
    require(env["reuse_adapter_sha256"] == oldenv["runner_sha256"], "reusable-dot adapter changed")
    for key in ("factor.py", "measure.py", "decode_graph_study.py", "model_runtime.py",
                "paged_decode.py", "free_generation.py"):
        require(env["hashes"][key] == oldenv["hashes"][key], f"frozen source changed: {key}")
    prompts = document(root, "independent-prompts.json")
    require(prompts == json.loads(source_prompts.read_text(encoding="utf-8-sig"))
            and [len(p["input_ids"]) for p in prompts] == LENGTHS, "changed prompt tokens or order")
    require(sha256((root/"independent-prompts.json").read_bytes()).hexdigest() == env["prompt_sha256"],
            "archived prompt bytes differ from execution")
    oldrows = lines(previous, "independent.jsonl")
    base, = [r for r in oldrows if r["phase"] == "teacher" and r["arm"] == "flash_eager"]
    free = lines(root, "timing.jsonl")
    warm = lines(root, "warmup.jsonl")
    audits = lines(root, "audit.jsonl")
    require(len(free) == len(ARMS)*len(TRIALS) and all(r["phase"] == "free" for r in free)
            and {(r["trial"], r["arm"]) for r in free} == set(itertools.product(TRIALS, ARMS)),
            "incomplete or duplicate timing records")
    order = [[r["arm"] for r in free if r["trial"] == n] for n in TRIALS]
    require(order == env["orders"], "actual arm order differs from recorded order")
    position_counts = [Counter(group[i] for group in order) for i in range(len(ARMS))]
    require(all(c == {a: 2 for a in ARMS} for c in position_counts), "unbalanced formal arm order")
    require(len(warm) == 4 and {r["arm"] for r in warm} == set(ARMS)
            and all(r["phase"] == "warmup" and r["trial"] == 0 for r in warm), "incomplete warmup")
    pages = {SEEDS[0]: base["pages"]}
    expected_fixed = set(itertools.product(SEEDS, ARMS))
    require(len(audits) == len(expected_fixed) and all(r["phase"] == "fixed" and r["trial"] == 0
            for r in audits) and
            {(r["page_seed"], r["arm"]) for r in audits} == expected_fixed, "incomplete fixed histories")
    for r in audits:
        if r["page_seed"] not in pages:
            pages[r["page_seed"]] = r["pages"]
    require(pages[SEEDS[0]] != pages[SEEDS[1]], "alternate seed did not change physical pages")
    for r in free + warm:
        require(r["page_seed"] == SEEDS[0], "formal or warm run uses a different seed")
        check_row(r, pages[SEEDS[0]])
    for r in audits:
        check_row(r, pages[r["page_seed"]])
    audit_output = {}
    for seed in SEEDS:
        results, gold, ids = {}, {}, {}
        for r in audits:
            if r["page_seed"] == seed:
                a = r["arm"]
                results[a], gold[a], ids[a] = fixed_history(r, pages[seed])
        require(all(gold[a] == gold["flash_eager"] for a in ARMS),
                "arms used different reference top-1 values for the same seed")
        against_same = {}
        for name in ("flash", "reuse"):
            a, b = name+"_graph", name+"_eager"
            equal = sum(x == y for x, y in zip(ids[a], ids[b]))
            require(results[a]["vs_own_eager"]["top1_equal"] == equal,
                    "fixed-history own-backend top1 audit disagrees with direct comparison")
            against_same[name] = {"top1_equal": equal, "total": BATCH*STEPS}
        audit_output[seed] = {"vs_flash_reference": results, "graph_vs_own_eager": against_same,
                              "physical_pages": pages[seed]}
    timing = four_arms(free)
    guarded = monitor(root, env, free+warm+audits)
    postflight = document(root, "postflight.json")
    captures = check_captures(document(root, "capture.json"), postflight, pages[SEEDS[0]])
    return {"monitor": guarded, "environment": {"model": env["model"], "dtype": env["dtype"],
            "gpu_name": env["gpu"], "package_versions": env["packages"]},
            "prompt_lengths": LENGTHS, "prompt_digest": digest(prompts),
            "device_captures": captures, "timing_order": order, **timing,
            "measured_replays_by_graph_arm":
                {a: sum(r["graph_replays"] for r in free if r["arm"] == a) for a in ARMS if a.endswith("_graph")},
            "full_window_replays_by_backend": postflight["graph_replays"],
            "fixed_history_by_page_seed": audit_output,
            "previous_eager": previous_window(previous, oldrows, timing["by_arm"], guarded["gpu_uuid"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path, default=folder / "previous")
    parser.add_argument("--prompts", type=Path, default=folder / "independent-prompts.json")
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.previous, args.prompts), indent=2, allow_nan=False))
