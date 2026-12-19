"""Development only. No holdout targets, candidates or metrics."""

import json
import tomllib
from pathlib import Path

from recsys.prepare import RAW, prepare, sha
from recsys.windows import DAY, GAP, boundaries, utc

REPORTS = Path("reports")
SQL = Path("sql")


def audit():
    import polars as pl
    from chdb import session

    cfg = tomllib.loads(Path("configs/protocol.draft.toml").read_text())
    assert [
        cfg["split"][k]
        for k in (
            "holdout_complete_days",
            "development_folds",
            "days_per_fold",
            "ranker_training_days",
            "snapshot_period_days",
            "purge_minutes",
        )
    ] == [28, 3, 14, 28, 7, 30]
    assert cfg["query"]["session_gap_minutes"] == cfg["query"]["horizon_minutes"] == 30
    REPORTS.mkdir(exist_ok=True)
    prepare()
    db = session.Session(str(Path("data/chdb").resolve()))

    def run(q):
        return str(db.query(q, "TabSeparatedRaw")).strip()

    def rows(q):
        return [json.loads(x) for x in str(db.query(q, "JSONEachRow")).splitlines()]

    for setting in (
        "max_threads=4",
        "max_memory_usage=3221225472",
        "max_bytes_before_external_sort=400000000",
        "max_bytes_before_external_group_by=400000000",
        "output_format_json_quote_64bit_integers=0",
    ):
        run("SET " + setting)
    print("ClickHouse", run("SELECT version()"))
    run("CREATE DATABASE IF NOT EXISTS rr")
    for name in ("sessions", "events", "properties", "categories"):
        run(f"DROP TABLE IF EXISTS rr.{name} SYNC")
    for stmt in (SQL / "schema.sql").read_text().split(";"):
        if stmt.strip():
            run(stmt)

    def source(name, schema):
        return f"file('{(RAW / name).resolve()}', CSVWithNames, '{schema}')"

    ev = source(
        "events.csv",
        "timestamp Int64, visitorid UInt32, event String, itemid UInt32, transactionid String",
    )
    first, last, count = map(
        int, run(f"SELECT min(timestamp),max(timestamp),count() FROM {ev}").split()
    )
    start, cut, end = boundaries(first, last)
    print("Boundaries", utc(first), utc(start), utc(cut), utc(end), utc(last))
    run(f"INSERT INTO rr.events SELECT * FROM {ev} WHERE timestamp < {cut}")
    cat = source("category_tree.csv", "categoryid UInt32, parentid String")
    run(f"INSERT INTO rr.categories SELECT * FROM {cat}")
    props = source(
        "item_properties_part*.csv",
        "timestamp Int64, itemid UInt32, property String, value String",
    )
    run(f"""INSERT INTO rr.properties SELECT * FROM {props}
        WHERE property IN ('available','categoryid') AND timestamp < {cut}""")
    print("Loaded")
    stats = {
        "version": run("SELECT version()"),
        "first": utc(first),
        "last": utc(last),
        "source_rows": count,
        "start": utc(start),
        "holdout": utc(cut),
        "end": utc(end),
    }
    stats["events"] = (
        rows("""SELECT event,count() AS n,uniqExact(visitorid) AS visitors,
        uniqExact(itemid) AS items,countIf((event='transaction') != (transactionid!='')) AS invalid_tx
        FROM rr.events GROUP BY event ORDER BY event""")
    )
    stats["overall"] = rows("""SELECT count() AS n,uniqExact(visitorid) AS visitors,
        uniqExact(itemid) AS items,max(ts) AS latest FROM rr.events""")[0]
    assert stats["overall"]["latest"] < cut
    stats["duplicates"] = int(
        run("""SELECT sum(n-1) FROM
        (SELECT count() n FROM rr.events GROUP BY visitorid,ts,itemid,event,transactionid
         SETTINGS optimize_aggregation_in_order=1)""")
    )
    stats["categories"] = rows("""SELECT count() AS n,uniqExact(categoryid) AS nodes,
        countIf(parentid='') AS roots,countIf(parentid!='' AND toUInt32OrZero(parentid)
        NOT IN (SELECT categoryid FROM rr.categories)) AS orphans FROM rr.categories""")[
        0
    ]
    stats["properties"] = (
        rows("""SELECT property,sum(n) AS records,uniqExact(itemid) AS items,
        countIf(lo!=hi) AS conflicts,max(ts) AS latest FROM
        (SELECT property,itemid,ts,count() n,min(value) lo,max(value) hi FROM rr.properties
        GROUP BY itemid,property,ts) GROUP BY property ORDER BY property""")
    )
    assert len(stats["properties"]) == 2 and all(
        r["latest"] < cut for r in stats["properties"]
    )
    stats["daily"] = rows("""SELECT toDate(fromUnixTimestamp64Milli(ts,'UTC')) AS day,
        count() AS n FROM rr.events GROUP BY day ORDER BY day""")
    assert len(stats["daily"]) == (cut - first) // DAY + 1
    assert {r["event"] for r in stats["events"]} == {"view", "addtocart", "transaction"}
    print("Building sessions")
    run(
        "CREATE TABLE rr.sessions ENGINE=MergeTree ORDER BY (anchor,visitorid,sid) AS "
        + (SQL / "sessions.sql").read_text()
    )
    stats["funnel"] = []
    stats["snapshots"] = []
    out = Path("data/snapshots")
    out.mkdir(exist_ok=True)
    for week in range(6):
        w = start + week * 7 * DAY
        stop = w + 7 * DAY
        path = (out / f"week_{week + 1}.parquet").resolve()
        q = f"""SELECT visitorid,sid,anchor,past,width,itemid,
            length(arrayFilter(i -> i != itemid,next_items)) AS targets
            FROM rr.sessions WHERE anchor >= {w} AND anchor < {stop}
            ORDER BY anchor,visitorid,sid"""
        run(q + f" INTO OUTFILE '{path}' TRUNCATE FORMAT Parquet")
        frame = pl.scan_parquet(path)
        fields = frame.collect_schema()
        assert fields.names() == [
            "visitorid",
            "sid",
            "anchor",
            "past",
            "width",
            "itemid",
            "targets",
        ]
        df = frame.collect()
        assert not df.null_count().sum_horizontal().item()
        assert df.unique(["visitorid", "sid"]).height == df.height
        assert df["anchor"].min() >= w and df["anchor"].max() < stop
        stats["snapshots"].append(
            {
                "week": week + 1,
                "start": utc(w),
                "stop": utc(stop),
                "rows": df.height,
                "schema": {k: str(v) for k, v in fields.items()},
                "sha256": sha(path),
            }
        )
        # Weekly scoring uses a continuous log. Only the end of each fold is censored.
        eligible = pl.col("anchor") < stop - (GAP if week % 2 else 0)
        valid = eligible & (pl.col("width") == 1)
        segment = (
            pl.when(pl.col("past") == 0)
            .then(pl.lit("0"))
            .when(pl.col("past") <= 5)
            .then(pl.lit("1–5"))
            .when(pl.col("past") <= 20)
            .then(pl.lit("6–20"))
            .otherwise(pl.lit("21+"))
        )
        groups = (
            df.group_by(segment.alias("segment"))
            .agg(
                pl.len().alias("total"),
                (~eligible).sum().alias("purged"),
                (eligible & (pl.col("width") > 1)).sum().alias("ambiguous"),
                valid.sum().alias("valid"),
                (valid & (pl.col("targets") > 0)).sum().alias("continued"),
                (valid & (pl.col("targets") > 1)).sum().alias("multi"),
            )
            .sort("segment")
        )
        for r in groups.to_dicts():
            assert r["total"] == r["valid"] + r["purged"] + r["ambiguous"]
            stats["funnel"].append(dict(week=week + 1, **r))
    # Export an input-only item snapshot at the start of development.
    # Conflicting attributes at the most recent timestamp are unknown.
    cat_path = (out / "catalog_dev_start.parquet").resolve()
    catalog = f"""WITH latest AS (
        SELECT itemid,property,argMax((lo,hi),ts) AS vals,max(ts) AS effective
        FROM (SELECT itemid,property,ts,min(value) AS lo,max(value) AS hi
              FROM rr.properties WHERE ts < {start} GROUP BY itemid,property,ts)
        GROUP BY itemid,property
    ), attrs AS (
        SELECT itemid,max(effective) AS updated,
          maxIf(vals.1,property='categoryid' AND vals.1=vals.2) AS category,
          maxIf(vals.1,property='available' AND vals.1=vals.2) AS availability
        FROM latest GROUP BY itemid
    )
    SELECT v.itemid, a.category, a.availability, a.updated
    FROM (SELECT DISTINCT itemid FROM rr.events WHERE event='view' AND ts < {start}) v
    LEFT JOIN attrs a ON v.itemid=a.itemid ORDER BY v.itemid"""
    run(catalog + f" INTO OUTFILE '{cat_path}' TRUNCATE FORMAT Parquet")
    catalog_df = pl.read_parquet(cat_path)
    assert catalog_df["updated"].max() < start
    assert catalog_df["itemid"].n_unique() == catalog_df.height
    stats["catalog"] = {
        "as_of": utc(start),
        "rows": catalog_df.height,
        "schema": {k: str(v) for k, v in catalog_df.schema.items()},
        "sha256": sha(cat_path),
        "no_category": (catalog_df["category"] == "").sum(),
        "availability": {
            str(a): n
            for a, n in catalog_df.group_by("availability")
            .len()
            .sort("availability")
            .iter_rows()
        },
    }
    db.close()
    (REPORTS / "audit.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    )
    from recsys.report import render

    render(stats)


if __name__ == "__main__":
    audit()
