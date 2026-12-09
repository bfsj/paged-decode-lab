"""Recompute paired comparisons from the monitored run, with no third-party packages."""
import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(rows, field, names, invert=False):
    trials = {name: {r["trial"]: field(r) for r in rows if r["arm"] == name} for name in names}
    assert all(set(t) == set(range(1,9)) for t in trials.values())
    stats = {name: median(t.values()) for name,t in trials.items()}
    changes = {}
    for a,b in zip(names, names[1:]):
        delta = [trials[b][i]-trials[a][i] for i in range(1,9)]
        changes[f"{b} minus {a}"] = dict(median=median(delta), lo=min(delta), hi=max(delta),
                                          better=sum((d>0 if invert else d<0) for d in delta))
    return dict(medians=stats, paired=changes)


def main(root):
    monitor = json.loads((root/"monitor-result.json").read_text())
    if not monitor["ok"]:
        raise ValueError("incomplete or contaminated run")
    gpu = read(root/"gpu.jsonl")
    assert not any(r["external"] for r in gpu) and sum(r["phase"]=="baseline" for r in gpu)==15
    model = read(root/"independent.jsonl")
    beams = read(root/"beam.jsonl")
    timed = [r for r in model if r["phase"] == "free"]
    assert len(timed)==24 and all(r["eager_layer_calls"]==36*64 for r in timed)
    for r in timed:
        assert len(r["decode_t_ns"])==64 and len(r["outputs"])==4
    names = ("flash_eager","broadcast_eager","dot_eager")
    result = dict(monitor_samples=len(gpu),max_sample_gap_s=max(b["start"]-a["start"] for a,b in zip(gpu,gpu[1:])),
                  tok_s=paired(timed,lambda r: 4*64*1e9/r["decode_t_ns"][-1],names,True))
    result["free_vs_flash"] = {}
    for name in names:
        per_trial = []
        for trial in range(1,9):
            base, = [r for r in timed if r["arm"]==names[0] and r["trial"]==trial]
            row, = [r for r in timed if r["arm"]==name and r["trial"]==trial]
            per_trial.append([next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                              for a,b in zip(base["outputs"], row["outputs"])])
        result["free_vs_flash"][name] = per_trial
    result["fixed_logits_vs_flash"] = {}
    for r in model:
        if r["phase"]=="fixed":
            checks = r["audit"]
            result["fixed_logits_vs_flash"][r["arm"]] = dict(
                top1_equal=sum(x==y for c in checks for x,y in zip(c["ids"],c["ref_ids"])),
                total=sum(len(c["ids"]) for c in checks),
                max_abs=max(max(c["max_abs"]) for c in checks), min_cosine=min(min(c["cosine"]) for c in checks))
    assert sum(r["phase"]=="fp64" and r["pass_tolerance"] for r in beams)==9
    result["beam_fp64_max_abs"]=max(r["max_abs"] for r in beams if r["phase"]=="fp64")
    result["beams"] = {}
    names = ("shared4","dot1","dot4")
    for length in (1024,2048):
        for width in (8,32):
            group = [r for r in beams if r.get("prompt_tokens")==length and r.get("width")==width]
            free = [r for r in group if r["phase"]=="free"]
            assert len(free)==24 and all(r["layer_calls"]==3*36 for r in free)
            reference, = [r for r in group if r["phase"]=="reference"]
            result["beams"][f"{length}x{width}"] = entry = {}
            for field in ("e2e_ms", "search_decode_ms"):
                entry[field] = paired(free,lambda r:r[field],names)
            for name in names:
                fixed, = [r for r in group if r["arm"]==name and r["phase"]=="fixed"]
                rows=[r for r in free if r["arm"]==name]
                entry[name] = dict(fixed_max_score_error=max(fixed["gold_candidate_max_score_error"]),
                                   min_free_paths_in_ref=min(len(set(map(tuple,r["paths"])) &
                                     set(map(tuple,reference["paths"]))) for r in rows),
                                   distinct_free_outputs=len({str(r["paths"]) for r in rows}))
            entry["cross_vs_single_ranked_equal_rounds"]=sum(
                next(r for r in free if r["arm"]=="dot1" and r["trial"]==i)["paths"] ==
                next(r for r in free if r["arm"]=="dot4" and r["trial"]==i)["paths"] for i in range(1,9))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
