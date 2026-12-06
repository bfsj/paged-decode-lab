"""Validate paged cache append and benchmark attention over 36 synthetic layer caches."""
import argparse
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import time

import torch
from nanovllm.layers.attention import store_kvcache
from backends import BenchBackend


BATCH, QHEADS, KVHEADS, DIM = 4, 32, 8, 128
PAGE, PAGES, WIDTH, LAYERS = 256, 24, 5, 36
SCALE = DIM ** -0.5
ATOL, RTOL = 0.012, 0.015
ANCHOR = (1024, 987, 950, 913)
ADJACENT = (1088, 1008, 973, 936)
SEPARATE = ("flash", "span64", "span128", "span256")
APPEND = ("flashappend", "fused64", "fused128", "fused256")
SHAPE = (PAGES, PAGE, KVHEADS, DIM)


def emit(f, row):
    print(json.dumps(row, allow_nan=False), file=f, flush=True)


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def page_lists(start, capacity_steps, seed):
    pool = list(range(PAGES))
    random.Random(seed).shuffle(pool)
    result = []
    for n in start:
        count = math.ceil((n+capacity_steps)/PAGE)
        if count > WIDTH or len(pool) < count:
            raise ValueError("case exceeds the declared page pool or table width")
        result.append(pool[:count])
        del pool[:count]
    return result


def gpu_int(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def addresses(pages, lens):
    tables, slots = [], []
    for ids, n in zip(pages, lens):
        valid = ids[:math.ceil(n/PAGE)]
        assert len(valid) == math.ceil(n/PAGE)
        tables.append(valid + [-1]*(WIDTH-len(valid)))
        slots.append(valid[-1]*PAGE+(n-1)%PAGE)
    return tables, slots


def noise(shape, generator):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)


def unroll(cache, pages, n):
    blocks = [cache[p] for p in pages[:math.ceil(n/PAGE)]]
    return torch.cat(blocks, dim=0)[:n]


def dense_reference(q, k, v, pages, lens):
    out = []
    for row, (ids, n) in enumerate(zip(pages, lens)):
        keys = unroll(k, ids, n).double()
        values = unroll(v, ids, n).double()
        queries = q[row].reshape(KVHEADS, QHEADS//KVHEADS, DIM).double()
        scores = torch.einsum("ghd,tgd->ght", queries, keys)*SCALE
        out.append(torch.einsum("ght,tgd->ghd", scores.softmax(-1), values).reshape(QHEADS, DIM))
    return torch.stack(out)


def initial_cache(pages, lengths, gen):
    # Use conspicuous finite sentinels. A masked zero softmax weight times a NaN
    # can contaminate an otherwise correct native dense/tiled implementation.
    k = torch.full(SHAPE, 19., dtype=torch.bfloat16, device="cuda")
    v = torch.full_like(k, -31.)
    for ids, n in zip(pages, lengths):
        for start in range(0, n, PAGE):
            count = min(PAGE, n-start)
            phys = ids[start//PAGE]
            k[phys, :count].copy_(noise((count, KVHEADS, DIM), gen))
            v[phys, :count].copy_(noise((count, KVHEADS, DIM), gen))
    return k, v


def write_reference(cache, values, slots):
    for row, slot in enumerate(slots):
        cache[slot//PAGE, slot%PAGE].copy_(values[row])


def compare_cache(actual, expected, slot_index):
    # Check every BF16 word, including old valid rows and never-used pages.
    diff = (actual.view(torch.int16) != expected.view(torch.int16)).view(PAGES*PAGE, -1)
    per_slot = diff.sum(1)
    changed_target = int(per_slot[slot_index].sum().item())
    changed_total = int(per_slot.sum().item())
    bad = per_slot.nonzero().flatten()[:8].tolist() if changed_total else []
    return {"target_mismatching_bf16": changed_target,
            "outside_target_mismatching_bf16": changed_total-changed_target,
            "first_bad_physical_slots": bad}


def accuracy(outdir):
    reasons = []
    archive = {}
    cases = (("boundaries", (62, 126, 254, 1022), 6, 613), ("model_start", ANCHOR, 4, 239))
    with (outdir/"correctness.jsonl").open("x", encoding="utf-8") as log:
        for label, start, steps, seed in cases:
            gen = torch.Generator(device="cuda").manual_seed(1045+seed)
            pages = page_lists(start, 64, seed)
            kr, vr = initial_cache(pages, start, gen)
            arms = {name: (BenchBackend(name), kr.clone(), vr.clone()) for name in SEPARATE+APPEND}
            archive[label] = []
            last_key = None
            for step in range(1, steps+1):
                lens = [n+step for n in start]
                table, slots = addresses(pages, lens)
                post = gpu_int(lens)
                pre = post-1
                physical = gpu_int(slots)
                slot_index = physical.long()
                block_table = gpu_int(table)
                # Separate source tensors also have different inter-row strides and
                # nonzero storage offsets. Channel and last-dimension strides are native.
                key = noise((BATCH, KVHEADS+5, DIM), gen)[:, 2:2+KVHEADS]
                val = noise((BATCH, KVHEADS+11, DIM), gen)[:, 5:5+KVHEADS]
                assert not key.is_contiguous() and not val.is_contiguous() and key.stride(0) != val.stride(0)
                mode = (step-1) % 3
                if mode == 2:
                    q = noise((BATCH, QHEADS, DIM), gen)
                else:
                    # Strongly attend to the new row, then to the preceding appended
                    # row on the next step, so a stale cache read has a visible cost.
                    q = (key if mode == 0 else last_key).repeat_interleave(QHEADS//KVHEADS, dim=1)
                    q = (q*1.5).contiguous()
                last_key = key
                write_reference(kr, key, slots)
                write_reference(vr, val, slots)
                ref = dense_reference(q, kr, vr, pages, lens)
                if not torch.isfinite(ref).all().item():
                    raise ValueError("independent reference read invalid KV")
                evidence = {"step": step, "post_lengths": lens, "slots": slots, "table": table,
                            "ref_fp64": ref.cpu(), "new_k": key.cpu(), "new_v": val.cpu(),
                            "actual_bf16": {}, "written_kv": {}}
                native = None
                for name, (op, k, v) in arms.items():
                    if name in SEPARATE:
                        store_kvcache(key, val, k, v, physical)
                        out = op.prepare_existing(q, k, v, block_table, post, SCALE)()
                    else:
                        out = op.append(q, key, val, k, v, block_table, post, physical, SCALE,
                                        pre_lens=pre)
                    if out.shape != q.shape or out.dtype != torch.bfloat16:
                        raise ValueError(f"unexpected output shape or dtype from {name}")
                    if name == "flash":
                        native = out.clone()
                    finite = torch.isfinite(out).all().item()
                    err = (out.double()-ref).abs()
                    outside = int((~torch.isclose(out.double(), ref, atol=ATOL, rtol=RTOL)).sum().item())
                    keys = compare_cache(k, kr, slot_index)
                    vals = compare_cache(v, vr, slot_index)
                    valid_kv = all(c["target_mismatching_bf16"] == c["outside_target_mismatching_bf16"] == 0
                                   for c in (keys, vals))
                    passed = finite and outside == 0 and valid_kv
                    emit(log, {"case": label, "seed": seed, "step": step, "arm": name,
                               "post_lengths": lens, "physical_slots": slots, "table": table,
                               "query_mode": ("current_key","previous_key","random")[mode],
                               "key_stride": list(key.stride()), "value_stride": list(val.stride()),
                               "checked_target_KV_bytes": 2*BATCH*KVHEADS*DIM*2,
                               "checked_pool_KV_bytes": 2*kr.numel()*kr.element_size(),
                               "k": keys, "v": vals, "finite": bool(finite),
                               "outside_fp64_tolerance": outside,
                               "max_abs_vs_fp64": err.max().item() if finite else None,
                               "max_abs_vs_separate_flash": (out.float()-native.float()).abs().max().item()
                               if finite and torch.isfinite(native).all().item() else None,
                               "atol": ATOL, "rtol": RTOL, "pass": bool(passed)})
                    if not passed:
                        reasons.append([label, step, name])
                    evidence["actual_bf16"][name] = out.cpu()
                    evidence["written_kv"][name] = [t.view(-1, KVHEADS, DIM)[slot_index].cpu()
                                                     for t in (k, v)]
                archive[label].append(evidence)
            del arms, kr, vr
    with (outdir/"correctness-tensors.pt").open("xb") as f:
        torch.save(archive, f)
    save_json(outdir/"correctness-summary.json", {
        "cases": [{"case": name, "pre_append_lengths": list(s), "updates": steps, "seed": seed}
                  for name, s, steps, seed in cases],
        "arms": list(SEPARATE+APPEND), "total_checks": sum(s for _, _, s, _ in cases)*8,
        "failed": reasons, "atol": ATOL, "rtol": RTOL})
    if reasons:
        raise ValueError(f"kernel correctness failed in {len(reasons)} checks")


def micro_shape(log, label, start, step, kv, queries, stream, replays):
    pages = page_lists(start, 64, 239)
    lens = [n+step for n in start]
    table, _ = addresses(pages, lens)
    post = gpu_int(lens)
    device_table = gpu_int(table)
    ops = {name: BenchBackend(name) for name in SEPARATE}
    calls = {}
    for name, op in ops.items():
        calls[name] = [op.prepare_existing(queries[layer], kv[0, layer], kv[1, layer],
                                           device_table, post, SCALE) for layer in range(LAYERS)]

    errors = dict.fromkeys(SEPARATE, 0.)
    for layer in range(LAYERS):
        ref = dense_reference(queries[layer], kv[0, layer], kv[1, layer], pages, lens)
        for name in SEPARATE:
            out = calls[name][layer]().double()
            if not torch.allclose(out, ref, atol=ATOL, rtol=RTOL):
                raise ValueError(f"micro {label}/{layer}/{name}: FP64 reference failed")
            errors[name] = max(errors[name], (out-ref).abs().max().item())

    graphs = {}
    for name in SEPARATE:
        for _ in range(3):
            for run in calls[name]:
                run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for run in calls[name]:
                run()
        graphs[name] = graph
        for _ in range(3):
            graph.replay()
        stream.synchronize()

    rows = []
    latin = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
    for trial, which in enumerate((0,1,2,3,2,0,3,1), 1):
        for pos, index in enumerate(latin[which], 1):
            name = SEPARATE[index]
            graph = graphs[name]
            graph.replay()   # condition each arm on a full identical walk through its layers
            stream.synchronize()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            stamp = time.time()
            begin.record(stream)
            for _ in range(replays):
                graph.replay()
            end.record(stream)
            end.synchronize()
            ms = begin.elapsed_time(end)
            row = dict(case=label, trial=trial, position=pos, arm=name, start_unix=stamp,
                       end_unix=time.time(), graph_replays=replays, layers_per_graph=LAYERS,
                       milliseconds=ms, us_per_layer=ms*1000/(replays*LAYERS))
            emit(log, row)
            rows.append(row)
    by_arm = {name: {r["trial"]: r["us_per_layer"] for r in rows if r["arm"] == name}
              for name in SEPARATE}
    differences = {}
    for name in SEPARATE:
        for baseline in ("span128","flash"):
            if name == baseline:
                continue
            values = [by_arm[name][i] - by_arm[baseline][i] for i in range(1,9)]
            differences[f"{name} minus {baseline}"] = dict(median_us=median(values), min_us=min(values),
                                                          max_us=max(values), faster=sum(v<0 for v in values))
    return dict(lengths=lens, page_table=table, unique_layer_KV_tensors=LAYERS,
                valid_kv_bytes_per_layer=sum(lens)*2*KVHEADS*DIM*2,
                max_abs_vs_fp64_36_layers=errors, per_arm_median_us={n:median(x.values()) for n,x in by_arm.items()},
                paired=differences)


def micro(outdir, replays):
    if replays <= 0:
        raise ValueError("number of graph replays must be positive")
    free, _ = torch.cuda.mem_get_info()
    needed = 2*LAYERS*math.prod(SHAPE)*2
    if free < needed + 768*2**20:
        raise RuntimeError(f"need {needed} bytes KV plus room for graph and CUDA workspaces; free {free}")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), (outdir/"micro-timing.jsonl").open("x", encoding="utf-8") as log:
        gen = torch.Generator(device="cuda").manual_seed(1045)
        kv = noise((2, LAYERS, *SHAPE), gen)
        queries = noise((LAYERS, BATCH, QHEADS, DIM), gen)
        results = {}
        for label, start, step in (("anchor-first", ANCHOR, 1), ("anchor-last", ANCHOR, 64),
                                   ("adjacent-first", ADJACENT, 1)):
            results[label] = micro_shape(log, label, start, step, kv, queries, stream, replays)
            stream.synchronize()
            gc.collect()
            print("micro", label, flush=True)
    save_json(outdir/"micro-summary.json", {
        "device": torch.cuda.get_device_name(), "mask": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "kv_source": "synthetic BF16; 36 disjoint layer slices; same order each arm; actual sequence lengths and seed 239",
        "work_scope": "already-populated KV, attention only, one full 36-layer walk in each captured graph",
        "kv_allocated_bytes": needed, "replays_per_sample": replays, "free_bytes_before_allocation": free,
        "tile_tokens": 32, "layers": LAYERS, "phases": results})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("correctness", "micro", "all"))
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--micro-replays", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    save_json(args.out/(args.phase+"-environment.json"), {
        "device": torch.cuda.get_device_name(), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda": torch.version.cuda, "packages": {p:version(p) for p in ("torch","triton","flash-attn")},
        "dtype": "bfloat16", "batch": BATCH, "page": PAGE, "pool_pages": PAGES, "width": WIDTH,
        "query_heads": QHEADS, "kv_heads": KVHEADS, "head_dim": DIM})
    if args.phase in ("correctness", "all"):
        accuracy(args.out)
        print("append correctness complete", flush=True)
    if args.phase in ("micro", "all"):
        micro(args.out, args.micro_replays)


if __name__ == "__main__":
    main()
