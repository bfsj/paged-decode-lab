"""Run a Linux GPU experiment after 15 idle samples and retain process attribution."""

import argparse
import csv
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def query(kind, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    )
    return [dict(zip(fields, (v.strip() for v in row))) for row in csv.reader(output.splitlines()) if row]


def sample(device, child):
    start = time.time()
    cards = query("gpu", ["index", "uuid", "name", "utilization.gpu", "memory.used", "memory.total"])
    card, = (card for card in cards if int(card["index"]) == device)
    apps = query("compute-apps", ["gpu_uuid", "pid", "process_name", "used_memory"])
    visible = [app for app in apps if app["gpu_uuid"] == card["uuid"]]
    for app in visible:
        try:
            app["group"] = os.getpgid(int(app["pid"]))
        except (ProcessLookupError, PermissionError, ValueError):
            app["group"] = None
        app["ours"] = child is not None and app["group"] == child.pid
    return dict(start=start, end=time.time(), card=card, processes=visible,
                phase="baseline" if child is None else "run",
                external=any(not app["ours"] for app in visible))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True, help="Physical nvidia-smi index, maps to cuda:0")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        p.error("specify -- COMMAND [ARG ...]")
    child = None
    manifest = dict(command=cmd, device=args.device, cwd=str(Path.cwd()), start=time.time(), ok=False)
    if Path("monitor-result.json").exists():
        p.error("choose a fresh output directory")
    with Path("gpu.jsonl").open("x", encoding="utf8", buffering=1) as f:
        def record():
            row = sample(args.device, child)
            print(json.dumps(row), file=f)
            if row["external"] or (child is None and int(row["card"]["utilization.gpu"]) != 0):
                raise RuntimeError("device busy or foreign/unattributed compute process observed")
            return row
        try:
            for _ in range(15):
                row = record()
                time.sleep(1)
            manifest["uuid"] = row["card"]["uuid"]
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=manifest["uuid"])
            child = subprocess.Popen(cmd, env=env, start_new_session=True)
            manifest["process_group"] = child.pid
            while child.poll() is None:
                record()
                time.sleep(1)
            record()
            manifest["exit"] = child.returncode
            if child.returncode:
                raise RuntimeError(f"experiment exit {child.returncode}")
            manifest["ok"] = True
        except BaseException as exc:
            manifest["reason"] = repr(exc)
            raise
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            manifest["end"] = time.time()
            with Path("monitor-result.json").open("x", encoding="utf8") as out:
                json.dump(manifest, out, indent=2)


if __name__ == "__main__":
    main()
