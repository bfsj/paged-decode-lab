"""Export the NVTX ranges and GPU kernel events used by check_profile.py."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from summarize import METHODS


def export(source, output):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ranges = [(start, end, name) for start, end, name in db.execute(
            "SELECT start, end, text FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"
        ) if name in METHODS]
        kernels = db.execute(
            "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.shortName ORDER BY k.start"
        ).fetchall()
        total, = db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    if len(kernels) != total or not kernels or {r[2] for r in ranges} != set(METHODS):
        raise ValueError("incomplete kernel names or benchmark ranges")

    # All events use the same origin, so durations and containment are preserved.
    origin = min(ranges[0][0], kernels[0][0])
    with output.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(output)) as out, out:
            out.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT)")
            out.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
                        "(start INTEGER, end INTEGER, kernel_name TEXT)")
            for table, rows in (("NVTX_EVENTS", ranges), ("CUPTI_ACTIVITY_KIND_KERNEL", kernels)):
                out.executemany(f"INSERT INTO {table} VALUES (?, ?, ?)",
                                ((start - origin, end - origin, name) for start, end, name in rows))
    except Exception:
        output.unlink()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="raw Nsight Systems SQLite export")
    parser.add_argument("output", type=Path, help="new timing-only SQLite file")
    args = parser.parse_args()
    export(args.source, args.output)
