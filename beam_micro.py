"""Matched, single-layer shared-prefix beam attention and KV movement timings."""

import hashlib
import json
import math
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch

from beam_attention import beam_decode


ARMS = (("private", 1), ("shared", 1), ("private", 4), ("shared", 4))
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SHAPES = tuple((width, length) for width in (8, 32) for length in (256, 1024, 2048))
SUFFIX = 3


def write_json(name, payload):
    with Path(name).open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2)


class GraphTimer:
    """Time eight fixed-address CUDA operations inside each graph replay."""

    def __init__(self, run):
        for _ in range(4):
            run()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for _ in range(8):
                self.output = run()
        for _ in range(3):
            self.graph.replay()
        torch.cuda.synchronize()

    def measure(self, replays=32):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = time.time()
        begin.record()
        for _ in range(replays):
            self.graph.replay()
        end.record()
        end.synchronize()
        return dict(start=start, end=time.time(), calls=8*replays,
                    us_per_call=begin.elapsed_time(end)*1000/(8*replays))


def reference(q, pk, pv, sk, sv):
    outputs = []
    for row in range(q.size(0)):
        k = torch.cat((pk[0], sk[row, :SUFFIX]), dim=0).double()
        v = torch.cat((pv[0], sv[row, :SUFFIX]), dim=0).double()
        scores = torch.einsum("ghd,tgd->ght", q[row].double().view(8, 4, 128), k) / math.sqrt(128)
        outputs.append(torch.einsum("ght,tgd->ghd", scores.softmax(-1), v).reshape(32, 128))
    return torch.stack(outputs)


def shape(width, length, timing, movement):
    seed = 1711 + width * 3 + length
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def sample(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)

    q = sample((width, 32, 128))
    pk, pv = (sample((1, length, 8, 128)) for _ in range(2))
    sk, sv = (sample((width, 4, 8, 128)) for _ in range(2))
    # Materialize physically disjoint rows. A broadcast view would confound the ablation.
    private_k, private_v = (x.expand(width, -1, -1, -1).clone() for x in (pk, pv))
    for original, private in ((pk, private_k), (pv, private_v)):
        assert private.is_contiguous() and private.stride(0) == original.numel()
        assert private.untyped_storage().nbytes() == width*original.untyped_storage().nbytes()
        assert torch.equal(original.expand_as(private), private)
    correct = dict(width=width, length=length, suffix_length=SUFFIX, seed=seed,
                   private_prefix_bytes=sum(x.untyped_storage().nbytes() for x in (private_k, private_v)),
                   shared_prefix_bytes=sum(x.untyped_storage().nbytes() for x in (pk, pv)),
                   suffix_capacity_bytes=sk.nbytes+sv.nbytes, paths={})
    dense = reference(q, pk, pv, sk, sv)
    graphs, results = {}, {}
    for index, (layout, group) in enumerate(ARMS):
        k, v = (pk, pv) if layout == "shared" else (private_k, private_v)
        def run(k=k, v=v, group=group):
            return beam_decode(q, k, v, sk, sv, SUFFIX, heads_per_program=group)
        actual = run()
        diff = (actual.double()-dense).abs()
        name = f"{layout}-{group}"
        results[name] = actual
        correct["paths"][name] = dict(max_abs=diff.max().item(), rms=diff.square().mean().sqrt().item(),
                                      passed=torch.allclose(actual.double(), dense, atol=0.012, rtol=0.015))
        if not correct["paths"][name]["passed"]:
            raise AssertionError(f"{width=} {length=} {name=} failed dense FP64")
        graphs[index] = GraphTimer(run)
    for group in (1, 4):
        exact = torch.equal(results[f"private-{group}"], results[f"shared-{group}"])
        correct[f"same_bits_shared_private_group{group}"] = exact
        if not exact:
            raise AssertionError("layout unexpectedly changed same-group outputs")
    for trial in range(8):
        for position, index in enumerate(ORDERS[trial % 4], 1):
            layout, group = ARMS[index]
            row = dict(width=width, length=length, trial=trial+1, position=position, layout=layout,
                       group=group, **graphs[index].measure())
            print(json.dumps(row), file=timing, flush=True)
    # A separate synthetic state-management diagnostic. Prefix K/V are immutable, so
    # neither layout copies them on parent changes. Benchmark only actual data movement.
    def copy_prompt():
        private_k.copy_(pk.expand_as(private_k))
        private_v.copy_(pv.expand_as(private_v))

    parents = []
    for step in range(3):
        order = torch.randperm(width, generator=generator, device="cuda")
        order[-1] = order[0]  # At least one surviving parent branches and one drops.
        parents.append(order)
    correct["parent_trace"] = [p.tolist() for p in parents]
    left = [torch.empty_like(sk), torch.empty_like(sv)]
    right = [torch.empty_like(sk), torch.empty_like(sv)]

    def reparent():
        active, scratch = left, right
        for step, order in enumerate(parents):
            for history, dest, new in zip(active, scratch, (sk, sv)):
                history[:, step].copy_(new[:, step])
                torch.index_select(history[:, :step+1], 0, order, out=dest[:, :step+1])
            active, scratch = scratch, active
        return active

    actual_k, actual_v = reparent()
    for base, actual in ((sk, actual_k), (sv, actual_v)):
        oracle = base[:, :0]
        for step, order in enumerate(parents):
            oracle = torch.cat((oracle, base[:, step:step+1]), dim=1)[order]
        if not torch.equal(actual[:, :3], oracle):
            raise AssertionError("suffix reorder differs from dense parent trace")
    movers = {"private_prefix_copy": GraphTimer(copy_prompt), "suffix_updates_and_reorders": GraphTimer(reparent)}
    for trial in range(8):
        for name in (list(movers) if trial % 2 == 0 else reversed(movers)):
            rec = dict(width=width, length=length, trial=trial+1, operation=name,
                       **movers[name].measure(replays=4))
            print(json.dumps(rec), file=movement, flush=True)
    return correct


def main():
    torch.set_num_threads(1)
    base = Path(__file__).resolve().parent
    write_json("environment.json", dict(
        host=platform.node(), gpu=torch.cuda.get_device_name(), uuid=os.environ.get("CUDA_VISIBLE_DEVICES"),
        python=platform.python_version(), torch=version("torch"), triton=version("triton"),
        cuda=torch.version.cuda, dtype="bfloat16", q_heads=32, kv_heads=8, head_dim=128,
        beam_widths=[8, 32], prefix_lengths=[256, 1024, 2048], suffix_length=SUFFIX,
        warmup_calls=4, warmup_graph_replays=3, operations_per_graph=8, timing_replays=32,
        rounds=8, orders=ORDERS, command=[sys.executable, *sys.orig_argv[1:]],
        sources={p:hashlib.sha256((base/p).read_bytes()).hexdigest()
                 for p in ("beam_micro.py", "beam_attention.py", "paged_decode.py", "gpu_watch.py")}))
    checks = []
    with Path("timing.jsonl").open("x") as timing, Path("movement.jsonl").open("x") as movement:
        for width, length in SHAPES:
            checks.append(shape(width, length, timing, movement))
            print(f"complete W={width} prefix={length}", flush=True)
    write_json("correctness.json", checks)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
