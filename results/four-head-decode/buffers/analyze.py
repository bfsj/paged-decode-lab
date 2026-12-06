"""Recompute the synchronous batch-4 eager decode comparison without a GPU."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


ARMS = ("flash_eager", "dot_eager", "reuse_eager")
PAIRS = (("reuse_eager", "dot_eager"), ("reuse_eager", "flash_eager"),
         ("dot_eager", "flash_eager"))
TRIALS = range(1, 9)
STEPS = 64
LENGTHS = [1024, 987, 950, 913]
BATCH = len(LENGTHS)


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


def check_monitor(root, records, env):
    guard = document(root, "monitor-result.json")
    gpu = lines(root, "gpu.jsonl")
    require(guard["ok"] and guard["exit"] == 0, "monitor rejected run or child failed")
    idle = [s for s in gpu if s["phase"] == "baseline"]
    active = [s for s in gpu if s["phase"] == "run"]
    require(len(idle) == 15 and active and gpu == idle + active, "missing idle/run coverage")
    require(all(s["external"] is False and not any(not p["ours"] for p in s["processes"])
                for s in gpu), "external process during idle/run monitor")
    require(all(s["card"]["uuid"] == guard["uuid"] for s in gpu), "monitored GPU changed")
    if isinstance(env.get("mask"), str) and env["mask"].startswith("GPU-"):
        require(env["mask"] == guard["uuid"], "runner and monitor GPU UUID differ")
    require(all(int(s["card"]["utilization.gpu"]) == 0 and not s["processes"] for s in idle),
            "non-idle baseline samples")
    gaps = [b["start"] - a["start"] for a, b in zip(gpu, gpu[1:])]
    require(all(g > 0 for g in gaps), "nonmonotonic monitor timestamps")
    require(all(guard["start"] <= r["start_unix"] < r["end_unix"] <= guard["end"]
                for r in records), "record outside monitor bounds")
    return {"gpu_uuid": guard["uuid"], "device": guard["device"], "idle_samples": len(idle),
            "run_samples": len(active), "largest_sample_gap_s": max(gaps),
            "run_process_visible_samples": sum(bool(s["processes"]) for s in active),
            "external_process_samples": 0}


def differences(current, reference):
    return [next((i for i, (x, y) in enumerate(zip(seq, ref)) if x != y), None)
            for seq, ref in zip(current, reference)]


def check_fixed(row, teacher, pages):
    entries = row["audit"]
    require(len(entries) == STEPS, "missing fixed-history steps")
    matched = 0
    max_abs = 0.
    mismatches = []
    for step, audit in enumerate(entries, 1):
        context = [length + step for length in LENGTHS]
        expected_tables = [table[:(length + 255) // 256] for length, table in zip(context, pages)]
        require(audit["step"] == step and audit["context"] == context and
                audit["tables"] == expected_tables, f"incorrect context or page table at step {step}")
        require(audit["ref_ids"] == [seq[step] for seq in teacher] and
                len(audit["ids"]) == len(audit["max_abs"]) == BATCH,
                f"reference history or batch mismatch at step {step}")
        for i, (a, b) in enumerate(zip(audit["ids"], audit["ref_ids"])):
            if a == b:
                matched += 1
            else:
                mismatches.append({"step": step, "request": i, "top1": a, "flash_top1": b})
        require(all(math.isfinite(x) for x in audit["max_abs"]), "non-finite logit error")
        max_abs = max(max_abs, *audit["max_abs"])
    return {"top1_equal_vs_flash": matched, "total": STEPS * BATCH,
            "max_abs_logit_error_vs_flash": max_abs, "mismatches": mismatches}


def check_buffers(root, rows):
    log = document(root, "buffers.json")
    sizes = [b["sizes_bytes"] for b in log["buffers"]]
    require(sizes and all(len(s) == 4 and min(s) > 0 for s in sizes), "missing workspace sizes")
    ptrs = [p for b in log["buffers"] for p in b["data_ptrs"]]
    require(len(ptrs) == 4*len(sizes) == len(set(ptrs)) and min(ptrs) > 0, "invalid resident pointers")
    require(len(log["visits"]) == len(rows), "missing buffer visits")
    for visit, r in zip(log["visits"], rows):
        require(visit["arm"] + "_eager" == r["arm"] and visit["layer_calls"] == r["eager_layer_calls"],
                "buffer visit does not match model run")
        if r["phase"] == "free":
            require(visit["resident_before"] == visit["resident_after"] == len(sizes),
                    "workspace set changed or uninitialized in timed run")
    return {"resident_sets": len(sizes), "bytes_per_set": [sum(s) for s in sizes],
            "changed_set_count_in_timed_rounds": 0, "stream_handle": log["single_cuda_stream"]}


def analyze(root, old):
    env = document(root, "environment.json")
    prompts = document(root, "independent-prompts.json")
    require(prompts == document(old, "independent-prompts.json") and
            [len(p["input_ids"]) for p in prompts] == LENGTHS, "prompt tokens differ from baseline")
    oldenv = document(old, "environment.json")
    for key in ("dtype", "model_config_sha256", "nano_sha256", "packages", "mask", "gpu", "eager"):
        require(env[key] == oldenv[key], f"{key} differs from baseline")
    for name in ("measure.py", "factor.py", "decode_graph_study.py", "model_runtime.py",
                 "free_generation.py", "paged_decode.py"):
        require(env["hashes"][name] == oldenv["hashes"][name], f"changed frozen source: {name}")
    require(env["arms"] == [s.split("_")[0] for s in ARMS] and env["page_seed"] == 239
            and env["page_size"] == 256 and env["gpu_pages"] == 24, "incorrect arms or page pool")
    oldrows = lines(old, "independent.jsonl")
    original = next(r for r in oldrows if r["phase"] == "teacher" and r["arm"] == ARMS[0])
    rows = lines(root, "independent.jsonl")
    by = {(r["phase"], r["trial"], r["arm"]): r for r in rows}
    expected = {("teacher", 0, ARMS[0])}
    expected.update((p, 0, a) for p in ("fixed", "warmup") for a in ARMS)
    expected.update(("free", n, a) for n in TRIALS for a in ARMS)
    require(len(by) == len(rows) and set(by) == expected, "missing, duplicate or unexpected records")
    for r in rows:
        require(r["steps"] == STEPS and r["batch"] == BATCH and r["eager_layer_calls"] == 36*STEPS
                and r["graph_replays"] == 0, "incorrect batch, step count or backend dispatch")
        require(r["page_seed"] == original["page_seed"] and r["pages"] == original["pages"],
                "physical page assignment differs from original")
        offsets = r["decode_t_ns"]
        require(len(offsets) == STEPS and all(x < y for x, y in zip([0] + offsets, offsets)),
                "missing or non-increasing decode timestamps")
        require(len(r["outputs"]) == BATCH and all(len(s) == STEPS+1 for s in r["outputs"]),
                "output must include first token from prefill and all decode steps")
    monitor = check_monitor(root, rows, env)
    buffers = check_buffers(root, rows)
    teacher = by["teacher", 0, ARMS[0]]["outputs"]
    fixed = {a: check_fixed(by["fixed", 0, a], teacher, original["pages"]) for a in ARMS}
    order = {n: [r["arm"] for r in rows if r["phase"] == "free" and r["trial"] == n]
             for n in TRIALS}
    require({order[n][0] for n in TRIALS} == set(ARMS),
            "each arm must appear first in at least one timed round")
    if "orders" in env:
        require([order[n] for n in TRIALS] ==
                [[ARMS[i] for i in indices] for indices in env["orders"]],
                "actual free rounds do not follow the recorded arm order")
    free = {}
    paired = {}
    all_equal = True
    for n in TRIALS:
        trial = {}
        for arm in ARMS:
            r = by["free", n, arm]
            wall = r["decode_t_ns"][-1] / 1e6
            trial[arm] = {"decode_ms": wall, "batch_step_ms": wall/STEPS,
                          "token_s": BATCH*STEPS*1000/wall}
        free[n] = trial
    free_audit = {}
    for a, b in PAIRS:
        comparison = f"{a} minus {b}"
        trials = {}
        differing = {}
        for n in TRIALS:
            trials[n] = {key: free[n][a][key] - free[n][b][key] for key in free[n][a]}
            # Index 0 is the token from prefill, 1..64 are generated in the timed loop.
            differing[n] = differences(by["free", n, a]["outputs"], by["free", n, b]["outputs"])
        summary = {key: stats([trials[n][key] for n in TRIALS]) for key in trials[1]}
        paired[comparison] = {"trials": trials, "summary": summary,
                              "faster_rounds": sum(trials[n]["decode_ms"] < 0 for n in TRIALS)}
        free_audit[comparison] = differing
        all_equal &= all(v is None for positions in differing.values() for v in positions)
    fixed_ids = [(x, y) for dot, reuse in zip(by["fixed", 0, ARMS[1]]["audit"],
                                              by["fixed", 0, ARMS[2]]["audit"])
                 for x, y in zip(dot["ids"], reuse["ids"])]
    return {"device_monitor": monitor, "buffers": buffers,
            "prompt_lengths": LENGTHS, "prompt_digest": digest(prompts),
            "page_seed": original["page_seed"], "physical_pages": original["pages"],
            "current_vs_original_teacher_first_mismatch": differences(teacher, original["outputs"]),
            "fixed_history": fixed,
            "fixed_reuse_vs_dot": {"top1_equal": sum(a == b for a, b in fixed_ids),
                                   "total": len(fixed_ids)},
            "all_free_outputs_equal_within_each_round": all_equal,
            "first_free_mismatch_index_by_request": free_audit, "arm_order": order,
            "per_round": free,
            "by_arm": {a: {k: stats([free[n][a][k] for n in TRIALS]) for k in free[1][a]}
                       for a in ARMS}, "paired": paired}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path,
                        default=Path(__file__).resolve().parent / "original-reference")
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.baseline), indent=2, allow_nan=False))
