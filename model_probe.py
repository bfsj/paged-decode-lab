"""Inject paged decode into a real Qwen3 nano-vLLM runner for fixed-history checks."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.layers import attention
from nanovllm.utils.context import reset_context
from model_runtime import ReplicaRunner, prefill
from benchmark import dense_reference
from paged_decode import paged_decode


def decode_logits(runner, tokens, pages):
    seq = Sequence(tokens.copy())
    seq.block_table = pages[:seq.num_blocks]
    inputs, positions = runner.prepare_decode([seq])
    scores = runner.run_model(inputs, positions, False)[0].float()
    reset_context()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    cfg = Config(args.model, max_num_batched_tokens=1024, max_model_len=1024, max_num_seqs=1)
    runner = ReplicaRunner(cfg, 0, 16)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = tokenizer.encode("用户希望更改售后工单的收货地址，请核对订单编号和客服记录。", add_special_tokens=False)
    records = []
    try:
        for size in (31,255,256,511):
            history = (base*40)[:size]
            flash_pages, triton_pages, scratch = [7,0,13], [5,10,3], [15,1,12]
            first = prefill(runner,history,flash_pages)
            also = prefill(runner,history,triton_pages)
            if not torch.equal(first, also):
                raise AssertionError("initial layer cache populations differ")
            history.append(int(first.argmax()))
            for step in range(1,9):
                gold = prefill(runner,history,scratch)
                flash = decode_logits(runner,history,flash_pages)
                calls = 0
                layer0 = {}
                def adapter(q,k_cache,v_cache,*,cache_seqlens,block_table,softmax_scale,causal):
                    nonlocal calls
                    if q.shape[1] != 1 or not causal:
                        raise ValueError("expected pure single-token causal decode")
                    case = (q[:,0].contiguous(), k_cache, v_cache, block_table, cache_seqlens)
                    actual = paged_decode(*case, scale=softmax_scale)
                    if calls == 0:
                        ref = dense_reference(case, torch.float64)
                        layer0.update(max_abs=(actual.double()-ref).abs().max().item(),
                                      rms=(actual.double()-ref).square().mean().sqrt().item(),
                                      passed=torch.allclose(actual.double(), ref, atol=0.012, rtol=0.015))
                    calls += 1
                    return actual.unsqueeze(1)
                with patch.object(attention, "flash_attn_with_kvcache", adapter):
                    custom = decode_logits(runner,history,triton_pages)
                if calls != cfg.hf_config.num_hidden_layers or not layer0["passed"]:
                    raise AssertionError((calls,layer0))
                row = dict(prompt_size=size, step=step, context=len(history), triton_calls=calls,
                           fixed_history_sha256=sha256(json.dumps(history).encode()).hexdigest(),
                           layer0=layer0, full_argmax=int(gold.argmax()), flash_argmax=int(flash.argmax()),
                           triton_argmax=int(custom.argmax()),
                           flash_triton_logit_cosine=float(torch.nn.functional.cosine_similarity(flash,custom,dim=0)),
                           flash_triton_max_abs=float((flash-custom).abs().max()),
                           gold_top_ids=gold.topk(5).indices.tolist(), gold_top_scores=gold.topk(5).values.tolist())
                records.append(row)
                # Force exact history even when a BF16 argmax changes.
                history.append(row["full_argmax"])
        Path("model.json").write_text(json.dumps(dict(model=args.model, output_positions=records),indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
