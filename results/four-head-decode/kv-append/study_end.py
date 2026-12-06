"""B4, five-column Graph study of separate/fused KV append and three attention spans."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import torch
import run_four as four
from backends import BenchBackend


old, dg = four.old, four.dg
BATCH, WIDTH, STEPS, SEED = 4, 5, 64, 239
LENGTHS = {"anchor": (1024,987,950,913), "adjacent": (1088,1008,973,936)}
SPANS = (64,128,256)
ARMS = ("flash","span64","span128","span256","flashappend","fused64","fused128","fused256")
# Williams square for even N: every arm occupies each position once, and every
# ordered pair of distinct arms is adjacent within a round exactly once.
ORDERS = [[ARMS[(k+r)%8] for k in (0,1,7,2,6,3,5,4)] for r in range(8)]


def require(value, message):
    if not value:
        raise ValueError(message)


def inputs(source, suite):
    cases=[]
    for record, length in zip(source,LENGTHS[suite],strict=True):
        ids=record["input_ids"]
        extra=length-len(ids)
        require(0<=extra<=len(ids),"prefix-extension rules do not fit original")
        cases.append(dict(id=record["id"],input_ids=ids[:extra]+ids))
    return cases


def first_step(runner,cases):
    runner.enforce_eager=True
    seqs,pages=dg.prepare(runner,cases,SEED,STEPS)
    ids,pos=runner.prepare_prefill(seqs)
    tokens=runner.run_model(ids,pos,True).argmax(1).tolist()
    four.reset_context()
    for seq,table,token in zip(seqs,pages,tokens):
        seq.append_token(token)
        seq.block_table=table[:seq.num_blocks]
    ids,pos=runner.prepare_decode(seqs)
    ctx=four.get_context()
    v=dict(input_ids=ids.clone(),positions=pos.clone(),slot_mapping=ctx.slot_mapping.clone(),
           context_lens=ctx.context_lens.clone(),block_tables=ctx.block_tables.clone(),
           outputs=torch.empty((BATCH,runner.config.hf_config.hidden_size),dtype=torch.bfloat16,device=ids.device))
    four.reset_context()
    require(tuple(v["block_tables"].shape)==(BATCH,WIDTH),"expected five-column capture")
    require(v["context_lens"].tolist()==[len(c["input_ids"])+1 for c in cases],"capture lengths")
    four.strict_buffers({"graph_vars":v},seqs,tokens,[len(s)-1 for s in seqs],[s.block_table for s in seqs])
    return v


def capture(runner,cases,name,probes=None):
    v=first_step(runner,cases)
    backend=BenchBackend(name)
    stream=torch.cuda.Stream()
    graph=torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before=four.sizes()
    start=time.perf_counter_ns()
    four.set_context(False,slot_mapping=v["slot_mapping"],context_lens=v["context_lens"],block_tables=v["block_tables"])
    try:
        with ExitStack() as stack:
            if probes is not None:
                modules=[m for m in runner.model.modules() if isinstance(m,old.attention.Attention)]
                require(len(modules)==36,"expected all 36 real Attention modules")
                for idx,module in enumerate(modules):
                    def observe(_module,args,layer=idx):
                        _,key,value=args
                        probes[0,layer].copy_(key)
                        probes[1,layer].copy_(value)
                    stack.enter_context(module.register_forward_pre_hook(observe))
            calls=stack.enter_context(backend.backend())
            with torch.cuda.stream(stream):
                v["outputs"].copy_(runner.model(v["input_ids"],v["positions"]))
            stream.synchronize()
            warm=calls[0]
            tick=time.perf_counter_ns()
            with torch.cuda.graph(graph,stream=stream):
                v["outputs"].copy_(runner.model(v["input_ids"],v["positions"]))
            torch.cuda.synchronize()
            capture_ms=(time.perf_counter_ns()-tick)/1e6
            recorded=calls[0]-warm
    finally:
        four.reset_context()
    require(warm==recorded==36,("wrong number of captured attention layers",name,warm,recorded))
    state=dict(graphs={BATCH:dg.ReplayCounter(graph)},graph_bs=[BATCH],graph_vars=v,graph_pool=graph.pool())
    details=dict(backend=name,table_width=WIDTH,buckets=[BATCH],witness=probes is not None,
                 capture_ms=capture_ms,init_ms=(time.perf_counter_ns()-start)/1e6,
                 before=before,after=four.sizes(),buffers={k:four.describe(t) for k,t in v.items()},
                 capture_lengths=v["context_lens"].tolist(),capture_slots=v["slot_mapping"].tolist(),
                 capture_pages=v["block_tables"].tolist(),kv_cache_ptr=runner.kv_cache.data_ptr(),
                 warm_layer_calls=warm,capture_layer_calls=recorded)
    # The backend can own graph-referenced tensors. The caller keeps it alive.
    return state,backend,details


def exercise(runner,states,cases,name,trial=0,graph=True,**kwargs):
    arm=name+("_graph" if graph else "_eager")
    return dg.exercise(runner,states,cases,arm,trial,page_seed=SEED,steps=STEPS,**kwargs)


def activate(runner,state):
    for key,value in state.items():
        setattr(runner,key,value)


def audit_writes(runner,cases,name,states,reference,log):
    cache=runner.kv_cache
    probes=torch.empty((2,36,BATCH,8,128),dtype=cache.dtype,device=cache.device)
    witness,owner,_=capture(runner,cases,name,probes)
    regular=states[name,4]
    native=runner.run_model
    _,pages=dg.prepare(runner,cases,SEED,STEPS)
    used={p for table in pages for p in table}
    guard_page=next(p for p in range(cache.size(2)) if p not in used)
    guard_value=123
    ticks=0

    def observed(ids,pos,is_prefill):
        nonlocal ticks
        if is_prefill:
            return native(ids,pos,True)
        ticks+=1
        ctx=four.get_context()
        slots=ctx.slot_mapping.long()
        lengths=ctx.context_lens.tolist()
        phys=slots//runner.block_size
        off=slots%runner.block_size
        actual=slots.tolist()
        expected=[table[(length-1)//runner.block_size]*runner.block_size+(length-1)%runner.block_size
                  for table,length in zip(pages,lengths)]
        require(len(set(actual))==BATCH and actual==expected,"slot alias or wrong physical target")
        guard=cache[:,:,guard_page,:BATCH]
        guard.fill_(guard_value)
        cache[:,:,phys,off]=float("nan")
        regular_logits=native(ids,pos,False)
        regular_values=cache[:,:,phys,off].clone()
        guard_regular=bool((guard==guard_value).all().item())
        cache[:,:,phys,off]=float("nan")
        probes.fill_(float("nan"))
        activate(runner,witness)
        try:
            witness_logits=native(ids,pos,False)
        finally:
            activate(runner,regular)
        witness_values=cache[:,:,phys,off]
        guard_witness=bool((guard==guard_value).all().item())
        # Compare each K and V element for each row at each physical layer. The
        # witness graph observed real inputs before append in this very forward.
        matches=(regular_values==probes).flatten(3).all(dim=-1)
        witness_matches=(witness_values==probes).flatten(3).all(dim=-1)
        finite=bool(torch.isfinite(probes).all().item())
        where_missing=(~matches).nonzero().tolist()
        witness_missing=(~witness_matches).nonzero().tolist()
        logits_equal=torch.equal(regular_logits,witness_logits)
        rec=dict(arm=name+"_graph",step=ticks,slots=actual,context=lengths,guard_page=guard_page,
                 ordinary_mismatch_kv_layer_row=where_missing,witness_mismatch_kv_layer_row=witness_missing,
                 compared_elements=probes.numel(),finite=finite,guard_regular=guard_regular,
                 guard_witness=guard_witness,logits_equal=logits_equal)
        old.emit(log,rec)
        require(finite and not where_missing and not witness_missing and guard_regular and guard_witness
                and logits_equal,("poisoned KV audit failed",rec))
        return regular_logits

    with patch.object(runner,"run_model",observed):
        row,_=exercise(runner,states,cases,name,reference=reference)
    require(ticks==row["graph_replays"]==witness["graphs"][BATCH].calls==STEPS,"incomplete KV audit")
    return dict(arm=name,steps=ticks,rows=BATCH,layers=36,elements_per_step=probes.numel(),guard_page=guard_page)


def anchor_selection(walls):
    wall={s:median(walls["span"+str(s)])/1e6 for s in SPANS}
    winner=min((128,64,256),key=wall.get)
    return dict(chosen_span=winner,anchor_separate_median_decode_ms=wall,
                selection_rule="lowest 8-round median cumulative decode wall time on anchor separate-write arms; tie order 128,64,256")


def run_suite(runner,cases,suite,base):
    folder=base/suite
    folder.mkdir()
    four.write(folder/"prompts.json",cases)
    states={}
    owners=[]
    captures=[]
    eager={n:BenchBackend(n) for n in ARMS}
    walls={n:[] for n in ARMS}
    kv_audits=[]
    for name in ARMS:
        state,owner,metadata=capture(runner,cases,name)
        states[name,4]=state  # dg.exercise's legacy dictionary key; physical tensor has five columns.
        owners.append(owner)
        captures.append(metadata)
        four.write(folder/"capture.json",captures)
        print(suite,"captured",name,flush=True)
    with patch.object(dg,"backend",lambda name:eager[name].backend()), patch.object(dg,"check_buffers",four.strict_buffers):
        _,ref=exercise(runner,states,cases,"flash",graph=False,collect=True)
        with (folder/"audit.jsonl").open("x",buffering=1) as log, (folder/"kv-audit.jsonl").open("x",buffering=1) as kvlog:
            for name in ARMS:
                row,_=exercise(runner,states,cases,name,reference=ref,audit=True)
                old.emit(log,dict(row,phase="fixed"))
                kv_audits.append(audit_writes(runner,cases,name,states,ref,kvlog))
                print(suite,"audited",name,flush=True)
        del ref
        four.write(folder/"kv-audit-summary.json",kv_audits)
        with (folder/"warmup.jsonl").open("x",buffering=1) as log:
            for name in ARMS:
                row,_=exercise(runner,states,cases,name)
                old.emit(log,dict(row,phase="warmup"))
        with (folder/"timing.jsonl").open("x",buffering=1) as log:
            for trial,order in enumerate(ORDERS,1):
                for name in order:
                    row,_=exercise(runner,states,cases,name,trial)
                    old.emit(log,dict(row,phase="free"))
                    walls[name].append(row["decode_t_ns"][-1])
                print(suite,"measured",trial,flush=True)
    for name,rec in zip(ARMS,captures):
        state=states[name,4]
        require(state["graphs"][BATCH].calls==11*STEPS,"unexpected graph replay count")
        require(runner.kv_cache.data_ptr()==rec["kv_cache_ptr"],"KV pool address changed")
        require(all(v.data_ptr()==rec["buffers"][key]["ptr"] for key,v in state["graph_vars"].items()),
                "graph input/output addresses changed")
    four.write(folder/"postflight.json",dict(arms=list(ARMS),replays_per_arm=11*STEPS,stable_addresses=True))
    for attr in ("graphs","graph_vars","graph_bs","graph_pool"):
        delattr(runner,attr)
    return walls


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--prompts",type=Path,required=True)
    args=parser.parse_args()
    base=Path.cwd()
    source=json.loads(args.prompts.read_bytes())
    require([len(c["input_ids"]) for c in source]==list(LENGTHS["anchor"]),"source cases changed")
    require([c["id"] for c in source]==list(range(4)),"source request identity changed")
    cfg=old.Config(args.model,max_model_len=2052,max_num_batched_tokens=4096,max_num_seqs=32)
    require(cfg.hf_config.num_hidden_layers==36 and cfg.hf_config.dtype==torch.bfloat16 and cfg.kvcache_block_size==256,
            "unsupported model")
    runner=old.ReplicaRunner(cfg,0,24)
    try:
        env=four.environment(args,args.prompts)
        import backends
        env.update(arms=ARMS,orders=ORDERS,prompt_lengths=LENGTHS,spans=SPANS,
                   runner_sha256=four.digest(Path(__file__)),backend_sha256=four.digest(Path(backends.__file__)),
                   run_four_sha256=four.digest(Path(four.__file__)),suites=list(LENGTHS))
        four.write(base/"environment.json",env)
        anchor=run_suite(runner,inputs(source,"anchor"),"anchor",base)
        choice=anchor_selection(anchor)
        choice["frozen_unix"]=time.time()
        four.write(base/"selection.json",choice)
        print("frozen",choice,flush=True)
        run_suite(runner,inputs(source,"adjacent"),"adjacent",base)
    finally:
        old.dist.destroy_process_group()


if __name__=="__main__":
    main()
