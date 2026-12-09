"""Qwen3-4B eager beam search with a 2x2 prefix-storage/query-head experiment."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter_ns, time
from unittest.mock import patch

import torch
import torch.distributed as dist
from flash_attn import flash_attn_func
from nanovllm.config import Config
from nanovllm.layers.attention import Attention
from nanovllm.utils.context import get_context, reset_context
from transformers import AutoTokenizer

from beam_attention import beam_decode
from model_runtime import ReplicaRunner, prefill


DEPTH = 4
ARMS = ("private1", "shared1", "private4", "shared4")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SHAPES = ((1024, 8), (1024, 32), (2048, 8), (2048, 32))


def make_prompt(tokenizer, length):
    records = []
    for i in range(100):
        kind = ("地址变更", "分拣扫描", "配送异常", "售后登记")[i % 4]
        records.append(f"工单第{i + 1}项【{kind}】：客服复核了订单编号{4500+i}、签收人和交接日期，"
                       "当前申请与最近一次出库扫描不一致，需要查阅配送和退款处理手册。")
    instruction = "\n请结合以上工单，生成一个用于检索知识库的简短查询，只输出查询关键词。\n查询："
    tail = tokenizer.encode(instruction, add_special_tokens=False)
    body = tokenizer.encode("\n".join(records), add_special_tokens=False)
    assert len(tail) < length <= len(body)
    return body[:length-len(tail)] + tail


def choose(logits, previous, width, audit):
    # With a fixed depth and EOS ignored, each row's best W exhausts the possible
    # global winners. The same topk tie rule is used in every backend.
    lp = torch.log_softmax(logits.float(), dim=-1)
    local, words = lp.topk(width, dim=-1)
    score, source = (local + previous[:, None]).flatten().topk(width)
    parent = source // width
    token = words.flatten().index_select(0, source)
    if audit:
        exhaustive = (lp + previous[:, None]).flatten().topk(width).values
        if not torch.equal(exhaustive, score):
            raise AssertionError("two-stage search dropped a higher-scoring candidate")
    return parent, token, score, lp


class BeamKV:
    def __init__(self, runner, width, prompt_length, arm):
        kv = runner.kv_cache
        planes, layers, pages, page_size, heads, dim = kv.shape
        source = kv.view(planes, layers, pages * page_size, heads, dim)[:, :, :prompt_length]
        rows = width if arm.startswith("private") else 1
        if rows == 1:
            self.prefix = source.unsqueeze(2)
        else:
            self.prefix = source.unsqueeze(2).expand(-1, -1, rows, -1, -1, -1).contiguous()
            if self.prefix.untyped_storage().data_ptr() == kv.untyped_storage().data_ptr():
                raise AssertionError("private prefix was not copied")
        self.suffix = kv.new_empty((planes, layers, width, DEPTH-1, heads, dim))
        self.arm, self.position, self.calls = arm, 0, 0
        self.group = 4 if arm.endswith("4") else 1

    def attend(self, layer_id, q, k, v, scale):
        self.calls += 1
        pk, pv = self.prefix[:, layer_id].unbind()
        sk, sv = self.suffix[:, layer_id].unbind()
        sk[:, self.position].copy_(k)
        sv[:, self.position].copy_(v)
        used = self.position + 1
        if self.arm == "flash_reference":
            width = q.size(0)
            keys = torch.cat((pk.expand(width, -1, -1, -1), sk[:, :used]), dim=1)
            values = torch.cat((pv.expand(width, -1, -1, -1), sv[:, :used]), dim=1)
            return flash_attn_func(q[:, None].contiguous(), keys, values, softmax_scale=scale,
                                   causal=False)[:, 0]
        return beam_decode(q, pk, pv, sk, sv, used, self.group, scale=scale)

    def reorder(self, parents):
        valid = self.suffix[:, :, :, :self.position+1]
        # index_select first, then copy: duplicate parent IDs are allowed. Both
        # layouts keep immutable, identical prompt rows in their original slots.
        valid.copy_(valid.index_select(2, parents))
        self.position += 1


@contextmanager
def beam_layers(runner):
    ids = {module: i for i, module in enumerate(m for m in runner.model.modules() if isinstance(m, Attention))}
    if len(ids) != 36:
        raise AssertionError("expected Qwen3-4B's 36 attention layers")
    original = Attention.forward
    current = [None]

    def forward(layer, q, k, v):
        if get_context().is_prefill:
            return original(layer, q, k, v)
        return current[0].attend(ids[layer], q, k, v, layer.scale)

    with patch.object(Attention, "forward", forward):
        yield current


def event():
    mark = torch.cuda.Event(enable_timing=True)
    mark.record()
    return mark


def reconstruct(tree):
    paths = [[]]
    for parents, tokens, _ in tree:
        paths = [paths[p] + [t] for p, t in zip(parents, tokens, strict=True)]
    return paths


def search(runner, current, prompt, width, arm, phase, trial, forced=None):
    pages = list(range((len(prompt)+runner.block_size-1) // runner.block_size))
    audit = phase in ("reference", "fixed")
    # Build the teacher tree outside timing, only in the separate diagnostic.
    gold = None if forced is None else [
        (torch.tensor(p, device="cuda"), torch.tensor(t, device="cuda"),
         torch.tensor(s, device="cuda", dtype=torch.float32)) for p, t, s in forced]
    torch.cuda.synchronize()
    start = time()
    tick = perf_counter_ns()
    marks = [event()]
    root = prefill(runner, prompt, pages)[None, :]
    previous = root.new_zeros(1)
    initial = choose(root, previous, width, audit)
    parents, token, score, lp = initial
    outputs = [(parents, token, score)]
    checked = []
    if gold:
        p, t, s = gold[0]
        checked.append((lp[p, t] + previous[p] - s).abs().max())
        parents, token, score = gold[0]
    marks.append(event())
    cache = BeamKV(runner, width, len(prompt), arm)
    current[0] = cache
    marks.append(event())
    for i in range(1, DEPTH):
        positions = torch.full((width,), len(prompt) + i - 1, device="cuda", dtype=torch.int64)
        logits = runner.run_model(token, positions, False)
        previous = score
        parents, token, score, lp = choose(logits, previous, width, audit)
        outputs.append((parents, token, score))
        if gold:
            p, t, s = gold[i]
            checked.append((lp[p, t] + previous[p] - s).abs().max())
            parents, token, score = gold[i]
        if i < DEPTH-1:
            cache.reorder(parents)
    marks.append(event())
    # Deliver all four levels (including parent ancestry) and the final W
    # candidate strings of IDs to the host. Tokenization/RPC are outside.
    tree = [(p.tolist(), t.tolist(), s.tolist()) for p, t, s in outputs]
    paths = reconstruct(tree) if forced is None else None
    wall = (perf_counter_ns() - tick) / 1e6
    end = time()
    if cache.calls != (DEPTH-1) * 36:
        raise AssertionError("unexpected number of model-layer decode calls")
    row = dict(phase=phase, trial=trial, arm=arm, width=width, prompt_tokens=len(prompt),
               start=start, end=end, e2e_ms=wall, root_ms=marks[0].elapsed_time(marks[1]),
               layout_ms=marks[1].elapsed_time(marks[2]), search_decode_ms=marks[2].elapsed_time(marks[3]),
               layer_calls=cache.calls, prefix_bytes=cache.prefix.numel()*cache.prefix.element_size(),
               suffix_capacity_bytes=cache.suffix.numel()*cache.suffix.element_size(),
               tree=tree, paths=paths,
               gold_candidate_max_score_error=[float(x) for x in checked])
    current[0] = None
    return row


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    args = p.parse_args()
    cfg = Config(args.model, max_num_batched_tokens=2048, max_model_len=2052, max_num_seqs=32)
    if (cfg.hf_config.num_hidden_layers, cfg.hf_config.num_attention_heads,
        cfg.hf_config.num_key_value_heads, cfg.hf_config.head_dim, str(cfg.hf_config.dtype)) != (
            36, 32, 8, 128, "torch.bfloat16"):
        raise ValueError("expected Qwen3-4B BF16")
    runner = ReplicaRunner(cfg, 0, 8)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = {size: make_prompt(tok, size) for size in (1024, 2048)}
    root = Path(__file__).resolve().parent
    files = ["beam_search_study.py", "beam_attention.py", "paged_decode.py", "model_runtime.py"]
    meta = dict(model=Path(args.model).name, gpu=torch.cuda.get_device_name(), mask=os.environ["CUDA_VISIBLE_DEVICES"],
                dtype=str(cfg.hf_config.dtype), packages={k:version(k) for k in
                ("torch", "triton", "transformers", "flash-attn")}, prompts=prompts, widths=[8,32],
                fixed_search_depth=DEPTH, eos_ignored=True, score="sum of FP32 log probabilities",
                model_config_sha256=sha256((Path(args.model)/"config.json").read_bytes()).hexdigest(),
                source_sha256={f:sha256((root/f).read_bytes()).hexdigest() for f in files})
    Path("environment.json").write_text(json.dumps(meta,indent=2)+"\n")
    try:
        with beam_layers(runner) as current, Path("search.jsonl").open("x",buffering=1) as out:
            for size, width in SHAPES:
                torch.cuda.empty_cache()
                def run(arm, phase, trial, forced=None):
                    row = search(runner, current, prompts[size], width, arm, phase, trial, forced)
                    print(json.dumps(row,separators=(",",":")), file=out)
                    return row
                reference = run("flash_reference", "reference", 0)["tree"]
                for arm in ARMS:
                    run(arm, "fixed", 0, reference)
                    run(arm, "warmup", 0)
                for trial in range(8):
                    for index in ORDERS[trial % 4]:
                        run(ARMS[index], "free", trial + 1)
                    print(size, width, trial + 1, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
