"""Diagnostic upper bounds only. Never feed target attributes to retrieval."""

import json
from pathlib import Path

import polars as pl
from chdb import session

from recsys.slices import CUT, DAY, ROOT, START


def study():
    q = (
        pl.read_parquet(ROOT / "queries.parquet")
        .filter(pl.col("truth").list.len() > 0)
        .explode("truth")
        .select("anchor", pl.col("truth").alias("itemid"))
    )
    q = q.with_columns(
        (pl.col("anchor") // DAY * DAY).alias("daily"),
        ((pl.col("anchor") - START) // (7 * DAY) * (7 * DAY) + START).alias("weekly"),
    )
    seen = (
        pl.read_parquet(ROOT / "views.parquet")
        .group_by("itemid")
        .agg((pl.col("d").min() * DAY).alias("first_day"))
    )
    db = session.Session(str(Path("data/chdb").resolve()))
    db.query("SET max_threads=4")
    db.query(f"""SELECT itemid,ts,value FROM rr.properties WHERE property='available' AND ts < {CUT}
        ORDER BY ts INTO OUTFILE '{(ROOT / "availability.parquet").resolve()}' TRUNCATE FORMAT Parquet""")
    db.close()
    changes = pl.read_parquet(ROOT / "availability.parquet")
    q = q.join(seen, on="itemid", how="left")
    for period in ["weekly", "daily", "anchor"]:
        q = q.sort(period).join_asof(
            changes,
            left_on=period,
            right_on="ts",
            by="itemid",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        # At request time inspect the property alone, regardless of prior views.
        flag = pl.col("value").fill_null("unknown")
        if period != "anchor":
            flag = (
                pl.when(
                    (pl.col("first_day") >= pl.col(period))
                    | pl.col("first_day").is_null()
                )
                .then(pl.lit("unseen"))
                .otherwise(flag)
            )
        q = q.with_columns(flag.alias(period + "_state")).drop("ts", "value")
    exp = json.loads(Path("reports/exposure.json").read_text())
    assert dict(q.group_by("weekly_state").len().iter_rows()) == dict(exp["statuses"])
    weekly = q.filter(pl.col("weekly_state") == "0")
    info = {
        s: dict(weekly.group_by(s + "_state").len().sort(s + "_state").iter_rows())
        for s in ["daily", "anchor"]
    }
    info["transition"] = (
        q.group_by("weekly_state", "daily_state")
        .len()
        .sort("weekly_state", "daily_state")
        .to_dicts()
    )
    Path("reports/availability.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    study()
