"""Cross-check measured kernel versions and beam attention edge cases (stdlib only)."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from summarize import check_monitor


def manifest(path):
    return {name: digest for digest, name in
            (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def check(root):
    tested = root / "correctness"
    fixed = root / "model/fixed-timing"
    versions = [
        manifest(tested / "source.sha256"),
        json.loads((root / "micro/environment.json").read_bytes())["sources"],
        json.loads((root / "model/environment.json").read_bytes())["source_sha256"],
        json.loads((fixed / "fixed-environment.json").read_bytes())["source_sha256"],
    ]
    for filename in ("beam_attention.py", "paged_decode.py"):
        if len({v[filename] for v in versions}) != 1:
            raise ValueError(f"different kernel revisions across experiments: {filename}")
    with ZipFile(root / "measured-sources.zip") as archive:
        for version in versions:
            for filename, digest in version.items():
                if sha256(archive.read(filename)).hexdigest() != digest:
                    raise ValueError(f"measured source mismatch: {filename}")
    for folder in (tested, root / "micro", root / "model", fixed):
        check_monitor(folder)
    for folder, index in ((tested, "raw.sha256"), (root / "model", "remote.sha256")):
        for filename, digest in manifest(folder / index).items():
            if filename == "../../../beam_fixed_search.py":
                actual = versions[-1]["beam_fixed_search.py"]
            else:
                actual = sha256((folder / filename).read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f"raw evidence changed: {folder.name}/{filename}")
    evidence = json.loads((tested / "correctness.json").read_bytes())
    cases = evidence["cases"]
    if (len(cases) != 84 or len(set(evidence["invalid_rejected"])) != 6
            or not all(r["fp64_passed"] and r["unused_suffix_equal"] for r in cases)
            or sum(r["exact_vs_shared"] is True for r in cases) != 40
            or any(r["exact_vs_shared"] is False for r in cases)):
        raise ValueError("beam edge case, FP64, or same-group layout regression")
    print("OK: identical measured kernels in four windows, 84 FP64 cases, 40 bitwise layout pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
