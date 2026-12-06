"""Rebuild the paired Graph timing and KV audit summaries with the standard library."""
import argparse
import csv
import json
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median


SUITES={"anchor":[1024,987,950,913],"adjacent":[1088,1008,973,936]}
SPANS=(64,128,256)
ARMS=("flash","span64","span128","span256","flashappend","fused64","fused128","fused256")
STEPS=64
BATCH=4
ROUNDS=8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def band(xs):
    return {"median":median(xs),"min":min(xs),"max":max(xs)}


def save_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def arm(row):
    name=row["arm"]
    require(name.endswith("_graph") and name[:-6] in ARMS,("unexpected model path",name))
    return name[:-6]


def window(folder):
    status=read(folder/"monitor-result.json")
    samples=lines(folder/"gpu.jsonl")
    baseline=[s for s in samples if s["phase"]=="baseline"]
    require(status.get("ok") and status["exit"]==0 and status["end"]>status["start"],"incomplete device window")
    require(len(baseline)==15 and len(samples)>15 and samples[:15]==baseline,"incomplete baseline")
    require(all(int(s["card"]["utilization.gpu"])==0 and not s["processes"] for s in baseline),"baseline load")
    require(all(not s["external"] and s["card"]["uuid"]==status["uuid"] for s in samples),"device attribution")
    starts=[s["start"] for s in samples]
    gaps=[b-a for a,b in zip(starts,starts[1:])]
    require(min(gaps)>0,"monitor samples out of order")
    return {"uuid":status["uuid"],"physical_index":status["device"],"baseline":len(baseline),
            "samples":len(samples),"max_sample_gap_s":max(gaps),"start":status["start"],"end":status["end"]}


def check_model_row(row, pages):
    require(row["batch"]==BATCH and row["steps"]==STEPS and row["page_seed"]==239,"shape or page seed changed")
    require(row["graph_replays"]==STEPS and row["eager_layer_calls"]==0,"backend or replay count changed")
    require(row["pages"]==pages and len(row["outputs"])==BATCH,"physical pages or batch changed")
    require(all(len(out)==STEPS+1 for out in row["outputs"]),"expected prefill token plus 64 decode tokens per request")


def audit(folder, pages):
    captured=read(folder/"capture.json")
    require([r["backend"] for r in captured]==list(ARMS),"missing ordinary capture")
    require(all(r["table_width"]==5 and r["buckets"]==[4] and not r["witness"] and
                r["warm_layer_calls"]==r["capture_layer_calls"]==36 for r in captured),"unsupported capture")
    post=read(folder/"postflight.json")
    require(post["stable_addresses"] and post["replays_per_arm"]==11*64 and post["arms"]==list(ARMS),"postflight")
    checks=lines(folder/"audit.jsonl")
    require([arm(r) for r in checks]==list(ARMS),"missing fixed-history audit")
    out={}
    for r in checks:
        check_model_row(r,pages)
        steps=r["audit"]
        require(r["phase"]=="fixed" and [s["step"] for s in steps]==list(range(1,65)),"wrong fixed history coverage")
        require(all(len(s["ref_ids"])==len(s["ids"])==len(s["max_abs"])==4 for s in steps),"incorrect fixed rows")
        errs=[v for s in steps for v in s["max_abs"]]
        require(all(math.isfinite(x) and x>=0 for x in errs),"nonfinite score error")
        out[arm(r)]={"top1_matches":sum(a==b for s in steps for a,b in zip(s["ref_ids"],s["ids"])),
                     "positions":256,"largest_abs_logit_diff":max(errs)}
    saved=read(folder/"kv-audit-summary.json")
    require([r["arm"] for r in saved]==list(ARMS) and all(r["steps"]==64 and r["rows"]==4 and
            r["layers"]==36 and r["elements_per_step"]==2*36*4*8*128 for r in saved),"KV summary mismatch")
    records=lines(folder/"kv-audit.jsonl")
    require([(arm(r),r["step"]) for r in records]==[(a,s) for a in ARMS for s in range(1,65)],"KV audit coverage")
    for r in records:
        require(r["guard_regular"] and r["guard_witness"] and r["logits_equal"] and r["finite"] and
                not r["ordinary_mismatch_kv_layer_row"] and not r["witness_mismatch_kv_layer_row"],"bad KV output")
        expected=[t[(L-1)//256]*256+(L-1)%256 for t,L in zip(pages,r["context"])]
        require(r["slots"]==expected and len(set(expected))==4 and
                r["compared_elements"]==2*36*4*8*128,"KV slot identity or size")
    return {"fixed_vs_flash_eager":out,"kv_checks_per_arm":64,"kv_elements_compared_per_step":2*36*4*8*128}


def comparisons():
    pairs=[("separate_vs_flash",f"span{s}","flash") for s in SPANS]
    pairs += [("separate_vs_span128",f"span{s}","span128") for s in (64,256)]
    pairs += [("fusion_vs_same_span",f"fused{s}",f"span{s}") for s in SPANS]
    pairs += [("native_append_vs_native_separate","flashappend","flash")]
    pairs += [("fusion_vs_native_append",f"fused{s}","flashappend") for s in SPANS]
    pairs += [("fusion_vs_native_separate",f"fused{s}","flash") for s in SPANS]
    return pairs


def model(folder, suite, env, monitor, rows_out, pairs_out):
    prompts=read(folder/"prompts.json")
    require([r["id"] for r in prompts]==list(range(4)) and
            [len(r["input_ids"]) for r in prompts]==SUITES[suite],"wrong cohort")
    records=lines(folder/"timing.jsonl")
    require([(r["trial"],arm(r)) for r in records]==[(n,a) for n,o in enumerate(env["orders"],1) for a in o],
            "missing, duplicated, or reordered formal measurements")
    pages=records[0]["pages"]
    physical=[p for row in pages for p in row]
    require(len(physical)==len(set(physical)) and min(physical)>=0 and max(physical)<24,"aliased physical pages")
    require([len(p) for p in pages]==[math.ceil((n+64)/256) for n in SUITES[suite]],"wrong reserved pages")
    warmups=lines(folder/"warmup.jsonl")
    require([arm(r) for r in warmups]==list(ARMS),"missing warmups")
    for r in warmups:
        check_model_row(r,pages)
        require(r["phase"]=="warmup","invalid warmup")
    quality=audit(folder,pages)
    costs=defaultdict(list)
    per_round={}
    for r in records:
        check_model_row(r,pages)
        times=r["decode_t_ns"]
        require(r["phase"]=="free" and len(times)==STEPS and all(a<b for a,b in zip([0]+times,times)),
                "invalid cumulative wall clock")
        require(monitor["start"]<=r["start_unix"]<r["end_unix"]<=monitor["end"],"timing outside monitored window")
        name=arm(r)
        seconds=times[-1]*1e-9
        m=dict(suite=suite,round=r["trial"],arm=name,decode_wall_ms=times[-1]/1e6,
               ms_per_step=seconds*1000/STEPS,tok_s=BATCH*STEPS/seconds)
        rows_out.append(m)
        costs[name].append(m)
        per_round[r["trial"],name]=(m,r["outputs"])
    metrics={a:{k:band([r[k] for r in rows]) for k in ("decode_wall_ms","ms_per_step","tok_s")}
             for a,rows in costs.items()}
    pair_stats={}
    for label,name,base in comparisons():
        rows=[]
        for t in range(1,ROUNDS+1):
            m,outs=per_round[t,name]
            b,gold=per_round[t,base]
            z=dict(suite=suite,round=t,comparison=label,arm=name,baseline=base,
                   delta_ms_step=m["ms_per_step"]-b["ms_per_step"],delta_tok_s=m["tok_s"]-b["tok_s"],
                   relative_tps_pct=100*(m["tok_s"]/b["tok_s"]-1),
                   same_free_sequences=sum(o==g for o,g in zip(outs,gold)),
                   same_free_decode_positions=sum(a==c for o,g in zip(outs,gold) for a,c in zip(o[1:],g[1:])))
            rows.append(z)
            pairs_out.append(z)
        pair_stats[f"{name}_minus_{base}"]={"group":label,"arm":name,"baseline":base,
            **{k:band([r[k] for r in rows]) for k in ("delta_ms_step","delta_tok_s","relative_tps_pct")},
            "faster_rounds":sum(r["delta_ms_step"]<0 for r in rows),"rounds":len(rows),
            "equal_free_sequences_per_round":[r["same_free_sequences"] for r in rows],
            "equal_free_decode_positions_per_round":[r["same_free_decode_positions"] for r in rows]}
    return dict(lengths=SUITES[suite],arms=metrics,paired=pair_stats,quality=quality,
                first_warmup_unix=min(r["start_unix"] for r in warmups),
                last_measured_unix=max(r["end_unix"] for r in records))


def verify_operator(folder):
    summary=read(folder/"correctness-summary.json")
    rows=lines(folder/"correctness.jsonl")
    expected={(c["case"],step,name) for c in summary["cases"]
              for step in range(1,c["updates"]+1) for name in ARMS}
    keys=[(r["case"],r["step"],r["arm"]) for r in rows]
    require(len(keys)==len(set(keys))==len(expected)==summary["total_checks"] and set(keys)==expected,"operator coverage")
    require(not summary["failed"] and all(r["pass"] and r["finite"] and r["outside_fp64_tolerance"]==0 and
            all(r[k]["target_mismatching_bf16"]==r[k]["outside_target_mismatching_bf16"]==0 for k in ("k","v"))
            for r in rows),"operator accuracy or page corruption")
    return {"checks":len(rows),"cases":summary["cases"],"atol":summary["atol"],"rtol":summary["rtol"],
            "max_abs_vs_fp64":max(r["max_abs_vs_fp64"] for r in rows)}


def verify_micro(folder):
    artifact=read(folder/"micro-summary.json")
    records=lines(folder/"micro-timing.jsonl")
    shapes={"anchor-first":("anchor",1),"anchor-last":("anchor",64),"adjacent-first":("adjacent",1)}
    arms=ARMS[:4]
    latin=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    wanted=[(case,t,position,arms[arm_idx]) for case in shapes
            for t,pattern in enumerate((0,1,2,3,2,0,3,1),1) for position,arm_idx in enumerate(latin[pattern],1)]
    require([(r["case"],r["trial"],r["position"],r["arm"]) for r in records]==wanted,"incomplete microbenchmark")
    count=artifact["replays_per_sample"]
    require(artifact["layers"]==36 and artifact["tile_tokens"]==32 and count>0,"micro config")
    times=defaultdict(lambda:defaultdict(list))
    for r in records:
        require(r["graph_replays"]==count and r["layers_per_graph"]==36 and
                r["milliseconds"]>0 and r["end_unix"]>r["start_unix"],"micro timing window")
        actual=r["milliseconds"]*1000/(count*36)
        require(math.isclose(actual,r["us_per_layer"],rel_tol=1e-12),"wrong per-layer time")
        times[r["case"]][r["arm"]].append(actual)
    for case,(suite,step) in shapes.items():
        source=artifact["phases"][case]
        require(source["lengths"]==[l+step for l in SUITES[suite]] and
                source["unique_layer_KV_tensors"]==36,"micro shape or KV rotation")
        for name in arms:
            require(math.isclose(median(times[case][name]),source["per_arm_median_us"][name],rel_tol=1e-12),
                    "wrong micro median")
            for baseline in ("span128","flash"):
                if name==baseline:
                    continue
                d=[a-b for a,b in zip(times[case][name],times[case][baseline])]
                recorded=source["paired"][f"{name} minus {baseline}"]
                require(all(math.isclose(func(d),recorded[key],rel_tol=1e-12,abs_tol=1e-12)
                            for key,func in (("median_us",median),("min_us",min),("max_us",max))) and
                        recorded["faster"]==sum(x<0 for x in d),"wrong micro paired difference")
    return {"unit":"device microseconds per layer, prewritten synthetic KV", "formal_records":len(records),
            "replays_per_sample":count,"phases":artifact["phases"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt",type=Path)
    parser.add_argument("--out",type=Path,default=Path("."))
    parser.add_argument("--operator-dir",type=Path)
    parser.add_argument("--timing-only",action="store_true")
    args=parser.parse_args()
    base=args.attempt
    env=read(base/"environment.json")
    require(env["steps"]==64 and env["batch"]==4 and env["page_table_width"]==5 and env["gpu_pages"]==24 and
            env["arms"]==list(ARMS) and env["spans"]==list(SPANS) and env["prompt_lengths"]==SUITES,"changed model config")
    orders=[[ARMS[(i+n)%8] for i in (0,1,7,2,6,3,5,4)] for n in range(8)]
    require(env["orders"]==orders,"wrong order schedule")
    monitor=window(base)
    raw=[]
    paired=[]
    suites={s:model(base/s,s,env,monitor,raw,paired) for s in SUITES}
    anchor=read(base/"anchor"/"prompts.json")
    adjacent=read(base/"adjacent"/"prompts.json")
    require(all(b["input_ids"]==a["input_ids"][:n-len(a["input_ids"])]+a["input_ids"]
                for a,b,n in zip(anchor,adjacent,SUITES["adjacent"])),"incorrect adjacent request derivation")
    selected=read(base/"selection.json")
    medians={s:suites["anchor"]["arms"][f"span{s}"]["decode_wall_ms"]["median"] for s in SPANS}
    winner=min((128,64,256),key=medians.get)
    require(winner==selected["chosen_span"] and all(math.isclose(v,selected["anchor_separate_median_decode_ms"][str(s)],
            rel_tol=1e-12) for s,v in medians.items()),"selection not reproducible")
    require(suites["anchor"]["last_measured_unix"]<=selected["frozen_unix"]<=suites["adjacent"]["first_warmup_unix"],
            "selection chronology")
    result=dict(scope="B4 x 64 free decode steps, 8 rounds; each difference is arm minus baseline within the same round",
                monitor=monitor,cohorts=suites,frozen_span=selected,
                source_sha256={s:digest_file(base/s/"timing.jsonl") for s in SUITES},timing_only=args.timing_only)
    if not args.timing_only:
        folder=args.operator_dir or base/"operator"
        result["operator_correctness"]=verify_operator(folder)
        result["operator_micro"]=verify_micro(folder)
        if folder.parent.resolve()!=base.resolve():
            result["operator_monitor"]=window(folder.parent)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"timings-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    save_csv(args.out/"timings-rounds.csv",raw)
    save_csv(args.out/"timings-paired.csv",paired)
    print(f"Verified {len(raw)} complete timing records, {len(paired)} paired contrasts; frozen span={winner}.")


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__=="__main__":
    main()
