"""Repeat frozen four-request eager decode, varying only dot scratch lifetime."""
import argparse
import ast
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
import triton
import nanovllm
import factor
import measure as old


ARMS = ("flash", "dot", "reuse")
FROZEN_ADAPTER = old.model_backend
PROFILE_STEPS = 8


def write(name, value):
    Path(name).write_text(json.dumps(value, indent=2))


def launch_ast(fn):
    """Fail closed if the reusable launch no longer matches frozen factor.dot_path."""
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return ast.dump(next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run"))


# Same compiled Triton functions and launch body as factor.dot_path.
_dot4 = factor._dot4
_merge = factor._merge


class Scratch:
    """One resident set per shape for this single-stream, sequential model forward."""
    def __init__(self):
        self.buffers = {}

    def path(self, case, span, tile):
        q, k, v, table, lengths = case
        batch, heads, dim = q.shape
        _, page, kv_heads, _ = k.shape
        width = table.size(1)
        splits = triton.cdiv(width * page, span)
        assert span % tile == page % tile == 0
        key = (q.device, q.dtype, batch, heads, dim, splits)
        buffers = self.buffers.get(key)
        if buffers is None:
            maxima = torch.empty((batch, heads, splits), device=q.device, dtype=torch.float32)
            sums = torch.empty_like(maxima)
            part = torch.empty((*maxima.shape, dim), device=q.device, dtype=torch.float32)
            out = torch.empty_like(q)
            buffers = self.buffers[key] = maxima, sums, part, out
        maxima, sums, part, out = buffers
        def run():
            _dot4[(batch, kv_heads, splits)](q,k,v,table,lengths,part,maxima,sums,
                heads,kv_heads,dim,page,width,dim**-.5,splits,span,tile,num_warps=4)
            _merge[(batch*heads,)](part,maxima,sums,out,splits,triton.next_power_of_2(splits),dim)
            return out
        return run

    def snapshot(self):
        return [{"key": str(key), "data_ptrs": [x.data_ptr() for x in buffers],
                 "sizes_bytes": [x.numel()*x.element_size() for x in buffers]}
                for key,buffers in self.buffers.items()]


class Study:
    def __init__(self):
        self.scratch = Scratch()
        self.stream = torch.cuda.current_stream()
        self.profile = False
        self.arm = None
        self.step = -1
        self.layer = 0
        self.active_step = False
        self.uses = []

    @contextmanager
    def backend(self, name):
        assert torch.cuda.current_stream() == self.stream
        before = len(self.scratch.buffers)
        with ExitStack() as stack:
            if name == "reuse":
                stack.enter_context(patch.object(old, "dot_path", self.scratch.path))
            count = stack.enter_context(FROZEN_ADAPTER("dot" if name=="reuse" else name))
            if self.profile:
                attention_call = old.attention.flash_attn_with_kvcache
                def marked(*args, **kwargs):
                    assert self.active_step and self.layer < 36
                    tag = f"attn:{name}:{self.step}:{self.layer}"
                    self.layer += 1
                    with torch.cuda.nvtx.range(tag):
                        return attention_call(*args, **kwargs)
                stack.enter_context(patch.object(old.attention, "flash_attn_with_kvcache", marked))
            yield count
        assert torch.cuda.current_stream() == self.stream
        self.uses.append(dict(arm=name, layer_calls=count[0], resident_before=before,
                              resident_after=len(self.scratch.buffers)))

    def timing(self, runner, tok):
        assert launch_ast(Scratch.path) == launch_ast(factor.dot_path)
        with patch.object(old, "ARMS", ARMS), patch.object(old, "model_backend", self.backend):
            with open("independent.jsonl", "x", buffering=1) as log:
                old.model_run(runner, tok, log)
        # One teacher, each arm fixed/warmup, then the eight rotated rounds.
        measured = self.uses[1+2*len(ARMS):]
        assert len(measured)==24 and all(r["layer_calls"] == 36*64 for r in measured)
        assert all(r["resident_before"]==r["resident_after"] for r in measured)
        write("buffers.json", {"single_cuda_stream": self.stream.cuda_stream,
                               "buffers": self.scratch.snapshot(), "visits": self.uses})

    def timeline(self, runner, cases):
        assert launch_ast(Scratch.path) == launch_ast(factor.dot_path)
        original_prepare = old.dg.prepare
        original_input = runner.prepare_decode
        original_reset = old.dg.reset_context

        def prepare(runner, cases, page_seed, steps):
            # Reserve for 64 even when sampling only the first eight decode steps.
            return original_prepare(runner, cases, page_seed, 64)

        def start_step(*args, **kwargs):
            assert not self.active_step
            self.step += 1
            self.layer = 0
            torch.cuda.nvtx.range_push(f"step:{self.arm}:{self.step}")
            self.active_step = True
            return original_input(*args, **kwargs)

        def end_step():
            original_reset()
            if self.active_step:
                assert self.layer == 36
                torch.cuda.nvtx.range_pop()
                self.active_step = False

        def exercise(arm):
            self.arm, self.step = arm, -1
            return old.dg.exercise(runner, {}, cases, arm+"_eager", 0, steps=PROFILE_STEPS)[0]

        with patch.object(old.dg,"prepare",prepare), patch.object(old.dg,"backend",self.backend):
            for arm in ARMS:
                exercise(arm)
            torch.cuda.synchronize()
            with patch.object(runner,"prepare_decode",start_step), patch.object(old.dg,"reset_context",end_step):
                self.profile = True
                torch.cuda.profiler.start()
                try:
                    rows = []
                    for arm in ARMS:
                        rows.append(exercise(arm))
                        assert self.step+1 == PROFILE_STEPS and not self.active_step
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.profiler.stop()
                    self.profile = False
        assert all(rows[0]["outputs"] == row["outputs"] for row in rows)
        write("profile-rows.json", rows)
        write("buffers.json", {"single_cuda_stream": self.stream.cuda_stream,
                               "buffers": self.scratch.snapshot(), "visits": self.uses})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--prompts", type=Path)
    args=parser.parse_args()
    if args.profile_only and not args.prompts:
        parser.error("--profile-only requires --prompts from the timing run")
    cfg = old.Config(args.model,max_model_len=2052,max_num_batched_tokens=4096,max_num_seqs=32)
    assert cfg.hf_config.num_hidden_layers == 36 and cfg.hf_config.dtype == torch.bfloat16
    runner = old.ReplicaRunner(cfg, 0, 24)
    try:
        src = Path(old.__file__).resolve().parent
        nano = Path(nanovllm.__file__).resolve().parent
        env = dict(model=args.model,model_config_sha256=sha256((Path(args.model)/"config.json").read_bytes()).hexdigest(),
                   gpu=torch.cuda.get_device_name(),mask=os.environ["CUDA_VISIBLE_DEVICES"],dtype=str(cfg.hf_config.dtype),
                   eager=True,orders=old.ORDERS,arms=ARMS,page_seed=239,page_size=cfg.kvcache_block_size,
                   gpu_pages=24,steps=64,profile_steps=PROFILE_STEPS,max_model_len=2052,
                   max_num_batched_tokens=4096,max_num_seqs=32,start=time.time(),profile_only=args.profile_only,
                   runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   packages={k:old.version(k) for k in ("torch","triton","flash-attn","transformers")},
                   hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in src.glob("*.py")},
                   nano_sha256={str(p.relative_to(nano)):sha256(p.read_bytes()).hexdigest() for p in nano.rglob("*.py")})
        write("environment.json",env)
        study=Study()
        if args.profile_only:
            cases = json.loads(args.prompts.read_bytes())
            assert [len(c["input_ids"]) for c in cases] == [1024,987,950,913]
            study.timeline(runner,cases)
        else:
            tokenizer=old.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
            study.timing(runner,tokenizer)
    finally:
        old.dist.destroy_process_group()


if __name__ == "__main__":
    main()
