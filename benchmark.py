"""Same-input CUDA benchmarks and reference checks for one attention layer."""

import argparse
import json
import math
import os
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import torch
from flash_attn import flash_attn_with_kvcache

from paged_decode import paged_decode


def make_case(lengths, dtype, seed, share_prefix=False):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    def noise(shape):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)
    batch, page = len(lengths), 256
    width = math.ceil(max(lengths)/page)
    # Randomized physical indices with unused holes. Dead entries are sentinels.
    table = torch.randperm(batch*width + 3, generator=generator, device="cuda")[:batch*width]
    table = table.reshape(batch, width).int().contiguous()
    for row, length in enumerate(lengths):
        table[row, math.ceil(length/page):] = -1
    if share_prefix:
        table[1:, 0] = table[0, 0].clone()
    shape = (batch*width+3, page, 8, 128)
    return (noise((batch, 32, 128)), noise(shape), noise(shape), table,
            torch.tensor(lengths, device="cuda", dtype=torch.int32))


def paths(case):
    q, k, v, table, lengths = case
    flat = table.flatten().long().clamp_min(0)
    def gather(cache):
        return cache.index_select(0, flat).reshape(q.size(0), -1, k.size(2), k.size(3))
    dense_k, dense_v = gather(k), gather(v)
    def flash(a, b, blocks):
        return flash_attn_with_kvcache(q.unsqueeze(1), a, b, cache_seqlens=lengths,
                                       block_table=blocks, causal=True).squeeze(1)
    return {"flash_dense": lambda: flash(dense_k, dense_v, None),
            "flash_paged": lambda: flash(k, v, table),
            "triton_serial": lambda: paged_decode(*case, split=False),
            "triton_split": lambda: paged_decode(*case),
            "gather_flash_dense": lambda: flash(gather(k), gather(v), None)}


def dense_reference(case, reference_dtype):
    q, k, v, table, lens = case
    out = []
    for row, length in enumerate(lens.tolist()):
        ids = table[row, :math.ceil(length/k.shape[1])].long()
        keys, vals = (a.index_select(0, ids).flatten(0,1)[:length].to(reference_dtype)
                      for a in (k,v))
        # GQA reference has no repeated KV allocations and no paged kernel.
        query = q[row].to(reference_dtype).reshape(8, 4, 128)
        scores = torch.einsum("ghd,tgd->ght", query, keys) / math.sqrt(128)
        out.append(torch.einsum("ght,tgd->ghd", scores.softmax(-1), vals).reshape(32,128))
    return torch.stack(out)


def correctness():
    records = []
    for dtype in (torch.float16, torch.bfloat16):
        for lengths, share in [([1, 31, 32, 33], False), ([127,128,129], False),
                               ([255,256,257,513], False), ([512,515,1024], True)]:
            case = make_case(lengths, dtype, 61, share)
            ref = dense_reference(case, torch.float64)
            errors = {}
            for name, run in paths(case).items():
                actual = run().double()
                diff = (actual-ref).abs()
                atol, rtol = (0.002, 0.003) if dtype == torch.float16 else (0.012, 0.015)
                errors[name] = dict(max_abs=diff.max().item(), rms=diff.square().mean().sqrt().item(),
                                    atol=atol, rtol=rtol, passed=torch.allclose(actual, ref, atol=atol, rtol=rtol))
            records.append(dict(dtype=str(dtype), lengths=lengths, shared_prefix=share, errors=errors))
    return records


def measure(batch, context, turns=8, replays=64):
    lengths = [max(1, context - (i*37) % (max(1,context//3))) for i in range(batch)]
    case = make_case(lengths, torch.bfloat16, 17 + batch + context)
    ops = paths(case)
    graphs = {}
    for name, run in ops.items():
        for _ in range(4):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        # Amortize host replay calls and event overhead across eight operations.
        with torch.cuda.graph(graph):
            for _ in range(8):
                output = run()
        graphs[name] = (graph, output)
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    order_rng = random.Random(124 + batch + context)
    records = []
    for turn in range(turns):
        order = list(ops)
        order_rng.shuffle(order)
        for position, name in enumerate(order):
            graph, _ = graphs[name]
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start = time.time()
            begin.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            records.append(dict(batch=batch, max_context=context, lengths=lengths, trial=turn+1,
                                position=position+1, name=name, start=start, end=time.time(),
                                calls=8*replays, us_per_call=begin.elapsed_time(end)*1000/(8*replays)))
    return records


def profile():
    ops = paths(make_case([1024,987,950,913], torch.bfloat16, 17+4+1024))
    for run in ops.values():
        for _ in range(5):
            run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for name, run in ops.items():
        with torch.cuda.nvtx.range(name):
            for _ in range(24):
                run()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile-only", action="store_true")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(17)
    if args.profile_only:
        return profile()
    meta = dict(gpu=torch.cuda.get_device_name(), mask=os.environ.get("CUDA_VISIBLE_DEVICES"),
                host=platform.node(), python=platform.python_version(), cuda=torch.version.cuda,
                packages={n:version(n) for n in ("torch", "triton", "flash-attn")})
    Path("environment.json").write_text(json.dumps(meta,indent=2))
    checks = correctness()
    Path("correctness.json").write_text(json.dumps(checks,indent=2))
    if not all(m["passed"] for row in checks for m in row["errors"].values()):
        raise AssertionError("reference check failed; see correctness.json")
    with Path("timing.jsonl").open("x") as log:
        for batch in (1,4,16):
            for context in (128,512,1024,2048):
                start = time.time()
                for row in measure(batch,context):
                    print(json.dumps(row),file=log)
                log.flush()
                print("measured",batch,context,round(time.time()-start, 2),flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
