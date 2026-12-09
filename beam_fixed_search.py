"""Repeat the primary long/wide case using the same dense-reference ancestry in all arms."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
import torch.distributed as dist
from nanovllm.config import Config
from transformers import AutoTokenizer

from beam_search_study import ARMS, ORDERS, BeamKV, ReplicaRunner, beam_layers, make_prompt, search


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    args = p.parse_args()
    ref = args.reference_dir
    initial = json.loads((ref/"environment.json").read_bytes())
    width, size = 32, 2048
    rows = (json.loads(line) for line in (ref/"search.jsonl").read_bytes().splitlines())
    ref_row, = (r for r in rows if (r["phase"],r["width"],r["prompt_tokens"]) == ("reference",width,size))
    gold = ref_row["tree"]
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = make_prompt(tok,size)
    if prompt != initial["prompts"][str(size)]:
        raise ValueError("fixed-history and free-search prompts differ")
    root = Path(__file__).resolve().parent
    files = ("beam_fixed_search.py","beam_search_study.py","beam_attention.py","model_runtime.py","paged_decode.py")
    hashes = {name: sha256((root/name).read_bytes()).hexdigest() for name in files}
    if any(hashes[name] != digest for name,digest in initial["source_sha256"].items()):
        raise ValueError("initial study source fingerprint mismatch")
    info = dict(gold_tree=gold, width=width, prompt_tokens=size, source_sha256=hashes,
                prior_measurements_sha256=sha256((ref/"search.jsonl").read_bytes()).hexdigest())
    Path("fixed-environment.json").write_text(json.dumps(info,indent=2)+"\n")
    cfg = Config(args.model,max_num_batched_tokens=2048,max_model_len=2052,max_num_seqs=32)
    runner = ReplicaRunner(cfg,0,8)
    try:
        with beam_layers(runner) as current, Path("fixed-timing.jsonl").open("x", buffering=1) as out:
            def run(arm, phase, trial):
                row = search(runner,current,prompt,width,arm,phase,trial,forced=gold)
                print(json.dumps(row,separators=(",",":")),file=out)
            for arm in ARMS:
                run(arm,"fixed_warmup",0)
            for trial in range(8):
                for index in ORDERS[trial%4]:
                    run(ARMS[index],"fixed_timed",trial+1)
                print("fixed",width,size,trial+1,flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
