"""One complete comparison on one idle RTX 4090; retain every admission attempt."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "frozen"
sys.path.insert(0, str(FROZEN))
from gpu_watch import query


def run(model, poll):
    env = dict(os.environ, PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(map(str, (ROOT, FROZEN, FROZEN/"upstream"))))
    with (ROOT/"availability.jsonl").open("a", buffering=1) as log:
        while True:
            cards = query("gpu", ["index", "name", "uuid", "utilization.gpu", "memory.used"])
            apps = query("compute-apps", ["gpu_uuid", "pid"])
            print(json.dumps(dict(time=time.time(), cards=cards, apps=apps)), file=log)
            occupied = {a["gpu_uuid"] for a in apps}
            free = sorted((c for c in cards if "4090" in c["name"] and
                           c["uuid"] not in occupied and int(c["utilization.gpu"]) == 0),
                          key=lambda c:int(c["index"]))
            if free:
                seq = max((int(p.name.split("-")[1]) for p in ROOT.glob("attempt-[0-9][0-9][0-9]")), default=0) + 1
                out = ROOT/f"attempt-{seq:03}"
                out.mkdir()
                cmd = [sys.executable, "-Bs", str(FROZEN/"profile_watch.py"), "--device", free[0]["index"],
                       "--", sys.executable, "-Bs", str(ROOT/"run_four.py"), "--model", model,
                       "--prompts", str(ROOT/"independent-prompts.json")]
                with (out/"run.log").open("x") as capture:
                    proc = subprocess.run(cmd, env=env, cwd=out, stdout=capture, stderr=subprocess.STDOUT)
                result = json.loads((out/"monitor-result.json").read_bytes())
                print(json.dumps({"attempt":out.name, "monitor":result}), flush=True)
                if proc.returncode == 0 and result["ok"]:
                    (ROOT/"completed.json").write_text(json.dumps({"attempt":out.name,"device":result["uuid"]}))
                    return
                if "foreign/unattributed" not in result.get("reason",""):
                    raise RuntimeError(f"Inspect {out}/run.log: {result}")
            time.sleep(poll)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--poll", type=int, default=30)
    args = parser.parse_args()
    with (ROOT/"waiter.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (ROOT/"completed.json").exists():
            run(args.model,args.poll)
