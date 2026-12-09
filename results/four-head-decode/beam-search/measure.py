"""Eager Qwen3-4B decode and shared-prefix beam search using frozen lab entry points."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
import triton
from transformers import AutoTokenizer
from nanovllm.config import Config
from nanovllm.layers import attention
import beam_search_study as bs
from beam_attention import beam_decode
from beam_dot import beam_dot
import decode_graph_study as dg
from free_generation import backend as stock_backend, SPECS
from full import broadcast_path
from factor import dot_path
from model_runtime import ReplicaRunner


ARMS = ("flash", "broadcast", "dot")
BEAMS = ("shared4", "dot1", "dot4")
ORDERS = ((0,1,2), (1,2,0), (2,0,1), (2,1,0), (0,2,1), (1,0,2), (0,1,2), (2,1,0))


def emit(file, rec):
    print(json.dumps(rec, allow_nan=False, separators=(",", ":")), file=file, flush=True)


@contextmanager
def model_backend(name):
    if name == "flash":
        with stock_backend(name) as counter:
            yield counter
        return
    counter = [0]
    def forward(q, k, v, *, cache_seqlens, block_table, softmax_scale, causal):
        assert causal and q.shape[1:] == (1, 32, 128) and softmax_scale == 128**-0.5
        counter[0] += 1
        case = q[:, 0].contiguous(), k, v, block_table, cache_seqlens
        span = 128 * triton.cdiv(block_table.size(1)*k.size(1), 64*128)
        run = (dot_path if name == "dot" else broadcast_path)(case, span, 32)
        return run()[:, None]
    with patch.object(attention, "flash_attn_with_kvcache", forward):
        yield counter


def model_run(runner, tok, log):
    cases = []
    for i, length in enumerate((1024,987,950,913)):
        _, _, _, body, question = SPECS[i]
        source = tok.encode(" ".join(f"{n}. {body}" for n in range(300)), add_special_tokens=False)
        tail = tok.encode(question, add_special_tokens=False)
        ids = source[:length-len(tail)] + tail
        assert len(ids) == length
        cases.append(dict(id=i, input_ids=ids))
    Path("independent-prompts.json").write_text(json.dumps(cases))
    def run(name, trial, phase, steps=64, **kwargs):
        row, gold = dg.exercise(runner, {}, cases, name+"_eager", trial, steps=steps, **kwargs)
        emit(log, dict(row, phase=phase))
        return gold
    with patch.object(dg, "backend", model_backend):
        gold = run("flash", 0, "teacher", collect=True)
        for name in ARMS:
            run(name, 0, "fixed", reference=gold, audit=True)
            run(name, 0, "warmup")
        del gold
        for trial, order in enumerate(ORDERS, 1):
            for i in order:
                run(ARMS[i], trial, "free")
            print("independent", trial, flush=True)


def numerical(log):
    generator = torch.Generator(device="cuda").manual_seed(1045)
    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=generator, dtype=torch.bfloat16)
    for prefix, width, used in ((257, 4, 3), (1024, 8, 1), (2048, 32, 3)):
        q = rand(width, 32, 128)
        pk, pv = rand(2, 1, prefix, 8, 128).unbind()
        sk, sv = rand(2, width, 5, 8, 128).unbind()
        gold = []
        for i in range(width):
            key = torch.cat((pk[0], sk[i, :used])).double()
            val = torch.cat((pv[0], sv[i, :used])).double()
            scores = torch.einsum("ghd,tgd->ght", q[i].double().view(8,4,128), key) * 128**-0.5
            gold.append(torch.einsum("ght,tgd->ghd", scores.softmax(-1), val).reshape(32,128))
        ref = torch.stack(gold)
        for name in BEAMS:
            args = (q,pk,pv,sk,sv,used)
            actual = (beam_decode(*args, 4) if name == "shared4" else
                      beam_dot(*args, 1 if name == "dot1" else 4, 128**-0.5)).double()
            err = (actual-ref).abs()
            passed = torch.allclose(actual, ref, atol=.012, rtol=.015)
            emit(log, dict(phase="fp64", width=width, prefix=prefix, used=used, arm=name,
                           max_abs=err.max().item(), pass_tolerance=passed))
            if not passed:
                raise ValueError("beam output outside FP64 tolerance")


def beams_run(runner, tok, log):
    original = bs.BeamKV.attend
    def attend(cache, layer, q, k, v, scale):
        if cache.arm not in ("dot1", "dot4"):
            return original(cache, layer, q, k, v, scale)
        cache.calls += 1
        pk, pv = cache.prefix[:, layer].unbind()
        sk, sv = cache.suffix[:, layer].unbind()
        sk[:, cache.position].copy_(k)
        sv[:, cache.position].copy_(v)
        return beam_dot(q, pk, pv, sk, sv, cache.position+1, 1 if cache.arm == "dot1" else 4, scale)
    with patch.object(bs.BeamKV, "attend", attend), bs.beam_layers(runner) as current:
        for size, width in bs.SHAPES:
            prompt = bs.make_prompt(tok, size)
            def run(name, phase, trial, forced=None):
                row = bs.search(runner, current, prompt, width, name, phase, trial, forced)
                emit(log, row)
                return row
            gold = run("flash_reference", "reference", 0)["tree"]
            for name in BEAMS:
                run(name, "fixed", 0, gold)
                run(name, "warmup", 0)
            for trial, order in enumerate(ORDERS, 1):
                for i in order:
                    run(BEAMS[i], "free", trial)
            print("beam", size, width, flush=True)


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("--model", required=True)
    model = args.parse_args().model
    cfg = Config(model, max_model_len=2052, max_num_batched_tokens=4096, max_num_seqs=32)
    assert cfg.hf_config.num_hidden_layers == 36 and cfg.hf_config.dtype == torch.bfloat16
    runner = ReplicaRunner(cfg, 0, 24)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    root = Path(__file__).resolve().parent
    env = dict(model=model, model_config_sha256=sha256((Path(model)/"config.json").read_bytes()).hexdigest(),
               gpu=torch.cuda.get_device_name(), mask=os.environ["CUDA_VISIBLE_DEVICES"],
               dtype=str(cfg.hf_config.dtype), eager=True, orders=ORDERS, start=time.time(),
               packages={k:version(k) for k in ("torch","triton","flash-attn","transformers")},
               hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")})
    import nanovllm
    nano = Path(nanovllm.__file__).parent
    env["nano_sha256"] = {str(p.relative_to(nano)):sha256(p.read_bytes()).hexdigest() for p in nano.rglob("*.py")}
    Path("environment.json").write_text(json.dumps(env, indent=2))
    try:
        with open("independent.jsonl","x") as independent, open("beam.jsonl","x") as beams:
            model_run(runner, tok, independent)
            numerical(beams)
            beams_run(runner, tok, beams)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
