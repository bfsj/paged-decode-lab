"""Replay both Beam experiments from their recorded outputs using the standard library."""

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    cmd = [sys.executable, "-X", "utf8", "-B"]
    study = ROOT / "results/4090-beam"
    for check, directory in (("check_beam_study.py", study),
                             ("check_beam_micro.py", study / "micro"),
                             ("check_beam_search.py", study / "model")):
        subprocess.run([*cmd, check, str(directory)], cwd=ROOT, check=True)
    dot = ROOT / "results/four-head-decode/beam-search"
    actual = subprocess.check_output([*cmd, "analyze.py", "attempt-001"], cwd=dot)
    if json.loads(actual) != json.loads((dot / "summary.json").read_bytes()):
        raise ValueError("Beam dot or independent decode summary differs from the archive")
    print("OK  all four Beam dot shapes and the independent decode control")


if __name__ == "__main__":
    main()
