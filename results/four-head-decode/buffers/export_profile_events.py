"""Export only the annotated ranges and CUDA events consumed by profile_summary."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def export(source, destination):
    with destination.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(destination, uri=True)) as db, db:
            db.execute("ATTACH DATABASE ? AS raw", (source.resolve().as_uri() + "?mode=ro",))
            db.execute("""CREATE TABLE NVTX_EVENTS AS
                SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value) AS text,NULL AS textId
                FROM raw.NVTX_EVENTS n LEFT JOIN raw.StringIds s ON s.id=n.textId
                WHERE n.end IS NOT NULL AND (coalesce(n.text,s.value) GLOB 'step:*'
                      OR coalesce(n.text,s.value) GLOB 'attn:*')""")
            db.execute("""CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL AS
                SELECT start,end,globalPid,correlationId,deviceId,streamId,shortName
                FROM raw.CUPTI_ACTIVITY_KIND_KERNEL ORDER BY rowid""")
            names = ["SELECT shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"]
            for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
                if db.execute("SELECT 1 FROM raw.sqlite_master WHERE name=?", (table,)).fetchone():
                    db.execute(f"CREATE TABLE {table} AS SELECT start,end,globalTid,correlationId,nameId FROM raw.{table}")
                    names.append(f"SELECT nameId FROM {table}")
            ids = " UNION ".join(names)
            db.execute(f"CREATE TABLE StringIds AS SELECT id,value FROM raw.StringIds WHERE id IN ({ids})")
    except Exception:
        destination.unlink()
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    export(args.source, args.destination)
