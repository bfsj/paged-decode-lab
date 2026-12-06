"""Recompute the four-head decode studies from archived measurements on a CPU."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(folder, *args):
    cmd = [sys.executable, "-X", "utf8", "-B", *map(str,args)]
    return subprocess.check_output(cmd, cwd=folder)


def compare(actual, expected):
    if actual != expected:
        raise ValueError("recomputed records differ from the archived report")


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.reader(f))


def main():
    archive = ROOT / "measured-sources.tar.gz"
    compare(hashlib.sha256(archive.read_bytes()).hexdigest(),
            "49cf18517e51b61d79969558eaeae0a949832d02f449eaa66592f2c01603b6f2")
    for name in ("buffers", "cuda-graph"):
        folder = ROOT / name
        compare(json.loads(run(folder, "analyze.py", "attempt-001")), read(folder/"summary.json"))
        print(f"OK {name}: all eight rounds match the archived summary")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        buffers = ROOT/"buffers"
        diagnosis = buffers/"diagnostic-001"
        run(buffers, "profile_summary.py", diagnosis/"decode.sqlite", "--output", out)
        compare(read(out/"profile-summary.json"), read(diagnosis/"profile-summary.json"))
        for file in ("profile-layers.csv","profile-steps.csv"):
            compare(csv_rows(out/file),csv_rows(diagnosis/file))
        print("OK Nsight events: every tagged layer and step matches the archive")
        last = ROOT/"kv-append"
        print(run(last,"analyze.py","attempt-001","--out",out).decode().strip())
        compare(read(out/"timings-summary.json"),read(last/"timings-summary.json"))
        for file in ("timings-rounds.csv","timings-paired.csv"):
            compare(csv_rows(out/file),csv_rows(last/file))
        run(last,"output_audit.py","attempt-001","--out",out)
        compare(read(out/"output-audit.json"),read(last/"attempt-001/output-audit.json"))
        print("OK both fixed-history and free-generation ledgers, KV writes and FP64 references")


if __name__=="__main__":
    main()
