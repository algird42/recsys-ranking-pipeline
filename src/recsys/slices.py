"""Export only the audited development history. Times are UTC milliseconds."""

import json
from datetime import datetime
from pathlib import Path

from recsys.windows import DAY, GAP

ROOT = Path("data/evaluation")
AUDIT = json.loads(Path("reports/audit.json").read_text())
START, CUT = [
    int(datetime.fromisoformat(AUDIT[k]).timestamp() * 1000)
    for k in ("start", "holdout")
]
if not (CUT - START == 42 * DAY):
    raise ValueError("Unexpected development window")


def export():
    from chdb import session

    ROOT.mkdir(exist_ok=True, parents=True)
    db = session.Session(str(Path("data/chdb").resolve()))

    def run(q):
        return str(db.query(q, "TabSeparatedRaw")).strip()

    run("SET max_threads=4")
    run("SET max_memory_usage=3221225472")
    for table, field in [
        ("events", "ts"),
        ("properties", "ts"),
        ("sessions", "anchor"),
    ]:
        if not (int(run(f"SELECT max({field}) FROM rr.{table}")) < CUT):
            raise ValueError("Development table overlaps holdout")
    if not (not any((row["conflicts"] for row in AUDIT["properties"]))):
        raise ValueError("Ambiguous property timestamps")

    def save(name, q):
        run(
            q
            + f" INTO OUTFILE '{(ROOT / name).resolve()}.parquet' TRUNCATE FORMAT Parquet"
        )

    save(
        "queries",
        f"""SELECT visitorid,anchor,itemid,past,
        arraySort(arrayFilter(i -> i != itemid,next_items)) AS truth
        FROM rr.sessions WHERE width=1 AND anchor >= {START} AND anchor < {CUT}
        AND modulo(anchor-{START},{14 * DAY}) < {14 * DAY - GAP}
        ORDER BY anchor,visitorid""",
    )
    # Day d is available only at midnight d+1. Count unique view ticks.
    save(
        "views",
        f"""SELECT intDiv(ts,{DAY}) AS d,itemid, count() AS n
        FROM (SELECT DISTINCT ts,visitorid,itemid FROM rr.events WHERE event='view')
        GROUP BY d,itemid ORDER BY d,itemid""",
    )
    save(
        "updates",
        f"""SELECT intDiv(ts,{DAY}) AS d,itemid,property,argMax(value,ts) AS v
        FROM rr.properties GROUP BY d,itemid,property ORDER BY d,itemid,property""",
    )
    for week in range(6):
        w = START + week * 7 * DAY
        save(
            f"edges{week}",
            f"""SELECT itemid, dst, count() AS n
            FROM rr.sessions ARRAY JOIN next_items AS dst
            WHERE width=1 AND anchor < {w - GAP} AND dst!=itemid
            GROUP BY itemid,dst ORDER BY itemid,dst""",
        )
    db.close()


if __name__ == "__main__":
    export()
