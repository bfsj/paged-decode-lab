"""Offline student-facing correctness ledger; reads archived JSONL, requires no GPU."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


ARMS=("flash","span64","span128","span256","flashappend","fused64","fused128","fused256")
BATCH,STEPS,LAYERS=4,64,36
ELEMENTS=2*LAYERS*BATCH*8*128


def require(ok,message):
    if not ok:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def index(records,key,desired):
    table={key(row):row for row in records}
    require(len(table)==len(records) and set(table)==set(desired),
            ("duplicate or missing archive rows",set(desired)-set(table),set(table)-set(desired)))
    return table


def name(row):
    require(row["arm"].endswith("_graph"),("expected Graph",row["arm"]))
    return row["arm"][:-6]


def divergence(ref,actual):
    require(len(ref)==len(actual)==STEPS+1,"expected prefill token and 64 decode tokens")
    return next((dict(position=i,flash_or_trial1=a,observed=b)
                 for i,(a,b) in enumerate(zip(ref,actual)) if a!=b),None)


def cohort(root):
    prompts=json.loads((root/"prompts.json").read_bytes())
    require([p["id"] for p in prompts]==list(range(BATCH)),"wrong input IDs")
    lengths=[len(p["input_ids"]) for p in prompts]
    keys=[(a,i) for a in ARMS for i in range(1,9)]
    timings=index(rows(root/"timing.jsonl"),lambda r:(name(r),r["trial"]),keys)
    audits=index(rows(root/"audit.jsonl"),name,ARMS)
    kv=index(rows(root/"kv-audit.jsonl"),lambda r:(name(r),r["step"]),
             [(a,i) for a in ARMS for i in range(1,STEPS+1)])
    result={}
    for arm in ARMS:
        aud=audits[arm]
        require(aud["phase"]=="fixed" and aud["graph_replays"]==STEPS and aud["eager_layer_calls"]==0,
                ("invalid fixed history",arm))
        require(len(aud["audit"])==STEPS and len(aud["pages"])==BATCH,"missing steps/pages")
        mismatches=[]
        max_err=-1
        kv_failures=[]
        guard_failures=0
        first_nonzero_logits=None
        for i,row in enumerate(aud["audit"],1):
            ctx=[n+i for n in lengths]
            ref=audits["flash"]["audit"][i-1]
            require(row["step"]==i and row["context"]==ctx and row["ref_ids"]==ref["ref_ids"],
                    ("misaligned teacher",arm,i))
            require(all(len(row[k])==BATCH for k in ("ids","ref_ids","max_abs")),("fixed rows",arm,i))
            for rid,(gold,observed,err) in enumerate(zip(row["ref_ids"],row["ids"],row["max_abs"])):
                require(math.isfinite(err) and err>=0,("invalid logits",arm,i,rid,err))
                if gold!=observed:
                    mismatches.append(dict(step=i,request=rid,flash_top1=gold,observed=observed))
                if err and first_nonzero_logits is None:
                    first_nonzero_logits=dict(step=i,request=rid)
                if err>max_err:
                    max_err=err
                    max_position=dict(step=i,request=rid)
            tables=[table[:math.ceil(n/256)] for table,n in zip(aud["pages"],ctx)]
            slots=[t[-1]*256+(n-1)%256 for t,n in zip(tables,ctx)]
            r=kv[arm,i]
            require(row["tables"]==tables and r["context"]==ctx and r["slots"]==slots and len(set(slots))==BATCH,
                    ("wrong layer/KV identity",arm,i))
            require(r["compared_elements"]==ELEMENTS and all(r["guard_page"] not in t for t in aud["pages"]),
                    ("wrong KV coverage/guard",arm,i))
            guard_failures+=int(not r["guard_regular"])+int(not r["guard_witness"])
            if (not r["finite"] or not r["guard_regular"] or not r["guard_witness"] or not r["logits_equal"]
                    or r["ordinary_mismatch_kv_layer_row"] or r["witness_mismatch_kv_layer_row"]):
                kv_failures.append(r)
        first_free_by_trial={}
        first_repeat_by_trial={}
        matched_free=matched_repeat=0
        for trial in range(1,9):
            r=timings[arm,trial]
            native=timings["flash",trial]
            initial=timings[arm,1]
            require(r["phase"]=="free" and r["graph_replays"]==STEPS and r["eager_layer_calls"]==0 and
                    r["pages"]==aud["pages"]==native["pages"],("wrong free trajectory",arm,trial))
            require(all(len(x["outputs"])==BATCH for x in (r,native,initial)),"expected four outputs")
            first_free_by_trial[trial]=[divergence(f,a) for f,a in zip(native["outputs"],r["outputs"])]
            first_repeat_by_trial[trial]=[divergence(f,a) for f,a in zip(initial["outputs"],r["outputs"])]
            matched_free+=first_free_by_trial[trial].count(None)
            if trial>1:
                matched_repeat+=first_repeat_by_trial[trial].count(None)
        result[arm]=dict(fixed=dict(top1_matches=BATCH*STEPS-len(mismatches),total=BATCH*STEPS,
                                     mismatches=mismatches,max_abs_logits=max_err,max_position=max_position,
                                     first_nonzero_logits=first_nonzero_logits),
                         free_vs_flash=dict(sequence_matches=matched_free,total=8*BATCH,
                                            first_by_trial_and_request=first_free_by_trial),
                         repeat_vs_trial1=dict(sequence_matches=matched_repeat,total=7*BATCH,
                                               first_by_trial_and_request=first_repeat_by_trial),
                         kv=dict(checks=STEPS,layers=LAYERS,target_rows_per_layer=BATCH,
                                 bf16_elements_per_step_per_graph=ELEMENTS,
                                 ordinary_plus_witness_guard_checks=2*STEPS,guard_failures=guard_failures,
                                 failed_steps=kv_failures))
    return dict(input_lengths=lengths,arms=result)


def operators(folder):
    records=rows(folder/"correctness.jsonl")
    combos=[(c,i,a) for c,total in (("boundaries",6),("model_start",4))
            for i in range(1,total+1) for a in ARMS]
    lookup=index(records,lambda r:(r["case"],r["step"],r["arm"]),combos)
    out={}
    for arm in ARMS:
        group=[v for k,v in lookup.items() if k[2]==arm]
        guard=inside=target_bytes=outside_bytes=0
        errs=[]
        failed=[]
        for r in group:
            targets=r["checked_target_KV_bytes"]
            full=r["checked_pool_KV_bytes"]
            require(targets==2*4*8*128*2 and full==2*24*256*8*128*2,
                    ("unexpected synthetic KV coverage",arm))
            require(r["atol"]==0.012 and r["rtol"]==0.015,"tolerance changed")
            target_bytes+=targets
            outside_bytes+=full-targets
            outside=sum(r[key]["outside_target_mismatching_bf16"] for key in ("k","v"))
            target=sum(r[key]["target_mismatching_bf16"] for key in ("k","v"))
            guard+=outside
            inside+=target
            finite=r["finite"] and r["max_abs_vs_fp64"] is not None and math.isfinite(r["max_abs_vs_fp64"])
            passed=finite and r["outside_fp64_tolerance"]==0 and target==0 and outside==0
            require(passed==r["pass"],("synthetic verdict inconsistent",r["case"],r["step"],arm))
            if finite:
                errs.append(r["max_abs_vs_fp64"])
            if not passed:
                failed.append([r["case"],r["step"]])
        out[arm]=dict(checks=len(group),failed=failed,max_abs_fp64=max(errs,default=None),
                      outside_tolerance_elements=sum(r["outside_fp64_tolerance"] for r in group),
                      target_compared_bytes=target_bytes,non_target_compared_bytes=outside_bytes,
                      target_bf16_mismatches=inside,non_target_bf16_mismatches=guard,
                      non_target_slots_checked_counting_repeats=len(group)*(24*256-BATCH))
    return out


def text_report(data):
    lines=["输出审计。自由生成的索引 0 表示 prefill 返回的首 token，1–64 为后续 decode。"]
    for suite,co in data["cohorts"].items():
        lines.append(f"\n{suite} 输入 {co['input_lengths']}。每一行按轮 1–8 与同轮原生 Flash 比较。")
        for a,r in co["arms"].items():
            fixed,free,repeat,kv=(r[k] for k in ("fixed","free_vs_flash","repeat_vs_trial1","kv"))
            examples=[]
            for positions in free["first_by_trial_and_request"].values():
                examples.append(tuple(None if x is None else x["position"] for x in positions))
            distributions=", ".join(f"{positions} × {n}" for positions,n in Counter(examples).items())
            lines.append(f"{a}: 固定 top-1 {fixed['top1_matches']}/256，max |Δlogit| {fixed['max_abs_logits']}, "
                         f"自由整条相同 {free['sequence_matches']}/32，四请求首次分叉 {distributions}；"
                         f"同臂对第1轮 {repeat['sequence_matches']}/28；KV 64 步中失败 {len(kv['failed_steps'])}。")
    lines.append("\n合成算子检查。每臂 10 个逐步对照，检查整个 24 页 K/V 池。")
    for arm,r in data["synthetic"].items():
        lines.append(f"{arm}: FP64 最大绝对误差 {r['max_abs_fp64']}, 超容差元素 {r['outside_tolerance_elements']}，"
                     f"目标/非目标 BF16 字不一致数 {r['target_bf16_mismatches']}/{r['non_target_bf16_mismatches']}。")
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt",type=Path)
    parser.add_argument("--out",type=Path,help="output directory; default is the attempt")
    args=parser.parse_args()
    data=dict(cohorts={s:cohort(args.attempt/s) for s in ("anchor","adjacent")},
              synthetic=operators(args.attempt/"operator"))
    out=args.out or args.attempt
    out.mkdir(parents=True,exist_ok=True)
    (out/"output-audit.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"output-audit.txt").write_text(text_report(data),encoding="utf-8")
    print("Verified both workload ledgers and synthetic records.",out)


if __name__=="__main__":
    main()
