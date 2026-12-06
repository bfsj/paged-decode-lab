"""B4 per-backend CUDA Graph vs eager on the frozen four-request decode."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
from nanovllm.utils.context import get_context, reset_context, set_context
import run_study as previous


old = previous.old
dg = old.dg
BATCH, WIDTH, STEPS, SEED = 4, 5, 64, 239
ARMS = ("flash_eager", "flash_graph", "reuse_eager", "reuse_graph")
# Each arm occupies every position twice. Within each cycle every possible
# distinct ordered pair appears once as consecutive arms in the same round.
LATIN = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))
ORDERS = tuple(tuple(ARMS[i] for i in LATIN[j]) for j in (0,1,2,3,2,0,3,1))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))


def sizes():
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())


def describe(tensor):
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), ptr=tensor.data_ptr())


def first_step(runner, cases):
    """Independent real prefill before capture. Seed and output budget match timing."""
    runner.enforce_eager = True
    seqs,pages = dg.prepare(runner,cases,SEED,STEPS)
    ids,pos = runner.prepare_prefill(seqs)
    first = runner.run_model(ids,pos,True).argmax(1).tolist()
    reset_context()
    for seq,table,token in zip(seqs,pages,first):
        seq.append_token(token)
        seq.block_table = table[:seq.num_blocks]
    ids,pos = runner.prepare_decode(seqs)
    ctx = get_context()
    v = dict(input_ids=ids.clone(), positions=pos.clone(), slot_mapping=ctx.slot_mapping.clone(),
             context_lens=ctx.context_lens.clone(), block_tables=ctx.block_tables.clone(),
             outputs=torch.empty((BATCH,runner.config.hf_config.hidden_size),
                                 dtype=torch.bfloat16, device=ids.device))
    reset_context()
    assert list(v["block_tables"].shape)==[BATCH,WIDTH]
    assert v["context_lens"].tolist()==[1025,988,951,914]
    assert v["slot_mapping"].tolist()==[s.block_table[-1]*runner.block_size+s.last_block_num_tokens-1 for s in seqs]
    return v


def capture(runner, cases, name, study):
    """Capture the 36-layer model only. Leave logits and readback in upstream run_model."""
    v = first_step(runner,cases)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = sizes()
    start = time.perf_counter_ns()
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    set_context(False, slot_mapping=v["slot_mapping"],context_lens=v["context_lens"],block_tables=v["block_tables"])
    try:
        # The backend context enters on the normal process stream. A dedicated
        # capture stream only touches this capture's own buffers. Synchronize both
        # transitions so the one-stream scratch is never shared concurrently.
        with study.backend(name) as count:
            with torch.cuda.stream(stream):
                v["outputs"].copy_(runner.model(v["input_ids"],v["positions"]))
            stream.synchronize()
            warm_count=count[0]
            capture_start=time.perf_counter_ns()
            with torch.cuda.graph(g,stream=stream):
                v["outputs"].copy_(runner.model(v["input_ids"],v["positions"]))
            torch.cuda.synchronize()
            capture_ms=(time.perf_counter_ns()-capture_start)/1e6
            captured_count=count[0]-warm_count
    finally:
        reset_context()
    assert (warm_count,captured_count)==(36,36)
    init_ms=(time.perf_counter_ns()-start)/1e6
    backend_buffers=study.scratch.snapshot()
    assert len(backend_buffers)==int(name=="reuse")
    state=dict(graphs={BATCH:dg.ReplayCounter(g)},graph_bs=[BATCH],graph_vars=v,graph_pool=g.pool())
    rec=dict(backend=name,table_width=WIDTH,buckets=[BATCH],warm_layer_calls=warm_count,
             capture_layer_calls=captured_count,capture_ms=capture_ms,init_ms=init_ms,
             before=before,after=sizes(),buffers={k:describe(t) for k,t in v.items()},
             capture_lengths=v["context_lens"].tolist(),capture_slots=v["slot_mapping"].tolist(),
             capture_pages=v["block_tables"].tolist(),scratch=backend_buffers,kv_cache_ptr=runner.kv_cache.data_ptr(),
             scope="36-layer model forward and copy to static hidden output; vocab projection/argmax/readback outside")
    return state,rec


def strict_buffers(state,seqs,new_tokens,pos,tables):
    original_buffers(state,seqs,new_tokens,pos,tables)
    padded=[list(t)+[-1]*(WIDTH-len(t)) for t in tables]
    observed=state["graph_vars"]["block_tables"]
    if tuple(observed.shape)!=(BATCH,WIDTH) or observed.tolist()!=padded:
        raise ValueError("stale or mis-sized static block tables (including inactive -1 columns)")


original_buffers = dg.check_buffers


def environment(args, prompt_path):
    root=Path(old.__file__).resolve().parent
    nano=Path(previous.nanovllm.__file__).resolve().parent
    return dict(model=args.model,model_config_sha256=digest(Path(args.model)/"config.json"),
                gpu=torch.cuda.get_device_name(),mask=os.environ["CUDA_VISIBLE_DEVICES"],dtype=str(torch.bfloat16),
                arms=ARMS, orders=ORDERS, steps=STEPS,batch=BATCH,page_seed=SEED,page_table_width=WIDTH,
                page_size=256,gpu_pages=24,max_model_len=2052,max_num_batched_tokens=4096,max_num_seqs=32,
                start=time.time(),prompt_sha256=digest(prompt_path),runner_sha256=digest(Path(__file__)),
                reuse_adapter_sha256=digest(Path(previous.__file__)),
                packages={k:old.version(k) for k in ("torch","triton","flash-attn","transformers")},
                hashes={p.name:digest(p) for p in root.glob("*.py")},
                nano_sha256={str(p.relative_to(nano)):digest(p) for p in nano.rglob("*.py")},
                legacy_exercise_dispatch_key=4, actual_graph_table_width=WIDTH,
                graph_scope="B4 only, each backend captured separately using real nonzero contexts")


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--prompts",type=Path,required=True)
    args=parser.parse_args()
    cases=json.loads(args.prompts.read_bytes())
    assert [len(c["input_ids"]) for c in cases]==[1024,987,950,913]
    assert previous.launch_ast(previous.Scratch.path)==previous.launch_ast(previous.factor.dot_path)
    Path("independent-prompts.json").write_bytes(args.prompts.read_bytes())
    cfg=old.Config(args.model,max_model_len=2052,max_num_batched_tokens=4096,max_num_seqs=32)
    assert cfg.hf_config.num_hidden_layers==36 and cfg.hf_config.dtype==torch.bfloat16 and cfg.kvcache_block_size==256
    runner=old.ReplicaRunner(cfg,0,24)
    try:
        write("environment.json",environment(args,args.prompts))
        eager=previous.Study()
        # Keep each capture and the scratch referenced by its recorded device
        # addresses alive. Eager uses its own scratch, disjoint from both captures.
        capturers={name:previous.Study() for name in ("flash","reuse")}
        states,captures={},[]
        for name,study in capturers.items():
            state,rec=capture(runner,cases,name,study)
            # Frozen exercise uses 4 as the ordinary (non-wide) lookup tag. The
            # actual graph is B4 x 5, as checked here and again on every audited step.
            assert tuple(state["graph_vars"]["block_tables"].shape)==(BATCH,WIDTH)
            states[(name,4)]=state
            captures.append(rec)
            write("capture.json",captures)
            print("captured",name,rec["capture_ms"],flush=True)

        def run(arm,trial=0,page_seed=SEED,**kwargs):
            return dg.exercise(runner,states,cases,arm,trial,page_seed=page_seed,steps=STEPS,**kwargs)

        with patch.object(dg,"backend",eager.backend), patch.object(dg,"check_buffers",strict_buffers):
            with open("audit.jsonl","x",buffering=1) as f:
                for seed in (SEED,613):
                    _,flash_ref=run("flash_eager",page_seed=seed,collect=True)
                    reuse_row,reuse_ref=run("reuse_eager",page_seed=seed,reference=flash_ref,audit=True,collect=True)
                    for arm in ARMS:
                        if arm=="reuse_eager":
                            row=reuse_row
                        else:
                            ref=reuse_ref if arm.startswith("reuse") else flash_ref
                            row,_=run(arm,page_seed=seed,reference=flash_ref,own_reference=ref,audit=True)
                        old.emit(f,dict(row,phase="fixed"))
                    del reuse_ref,flash_ref
            with open("warmup.jsonl","x",buffering=1) as f:
                for arm in ARMS:
                    row,_=run(arm)
                    old.emit(f,dict(row,phase="warmup"))
            with open("timing.jsonl","x",buffering=1) as f:
                for trial,order in enumerate(ORDERS,1):
                    for arm in order:
                        row,_=run(arm,trial)
                        old.emit(f,dict(row,phase="free"))
                    print("completed",trial,flush=True)
        for rec in captures:
            name=rec["backend"]
            current=states[(name,4)]["graph_vars"]
            assert all(t.data_ptr()==rec["buffers"][key]["ptr"] for key,t in current.items())
            assert capturers[name].scratch.snapshot()==rec["scratch"]
            assert runner.kv_cache.data_ptr()==rec["kv_cache_ptr"]
        write("postflight.json",dict(eager_scratch=eager.scratch.snapshot(),graph_pointers_verified=True,
                                     graph_replays={k[0]:v["graphs"][BATCH].calls for k,v in states.items()}))
    finally:
        old.dist.destroy_process_group()


if __name__ == "__main__":
    main()
