"""Paired visitor bootstrap and descriptive slices on development only."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from recsys.slices import ROOT

R = Path("reports")
KEY = ["visitor", "anchor"]


def interval(data, contrasts, reps=2000):
    # Reuse the same resampled visitors across contrasts. Sum over queries
    # within each cluster, then divide by the resampled number of queries.
    groups = (
        data.group_by("visitor")
        .agg(pl.len().alias("n"), *[pl.col(k).sum() for k in contrasts])
        .sort("visitor")
    )
    a = groups.select("n", *contrasts).to_numpy().astype(float)
    rng = np.random.default_rng(42)
    out = np.empty((reps, len(contrasts)))
    for i in range(reps):
        counts = np.bincount(rng.integers(len(a), size=len(a)), minlength=len(a))
        s = counts @ a
        out[i] = s[1:] / s[0]
    return {
        k: [data[k].mean(), *np.quantile(out[:, j], [0.025, 0.975]).tolist()]
        for j, k in enumerate(contrasts)
    }


def compare():
    df = pl.concat(
        [pl.read_parquet(ROOT / f"scores{j}.parquet") for j in range(6)]
    ).sort("policy", "model", *KEY)
    ex = json.loads((R / "exposure.json").read_text())
    weekly = df.filter(pl.col("policy") == "weekly")

    def aggregate(d, keys):
        return (
            d.group_by(keys)
            .agg(
                pl.len().alias("n"),
                pl.mean("ndcg", "hr", "recall", "oracle", "reachable", "ceiling"),
            )
            .sort(keys)
            .to_dicts()
        )

    overall = aggregate(df, ["policy", "model"])
    for row in overall:
        x = [
            r for r in ex["weekly"] if all(r[k] == row[k] for k in ["policy", "model"])
        ]
        assert len(x) == 6
        for key in ["coverage", "head"]:
            row[key] = sum(r[key] for r in x) / 6
        row["hits1000"] = 1000 * row["hr"] * row["n"] / sum(r["requests"] for r in x)
    pivot = (
        df.with_columns(pl.concat_str("policy", "model", separator="_").alias("key"))
        .pivot(on="key", index=KEY + ["week", "segment"], values="ndcg")
        .sort(KEY)
    )
    assert pivot.null_count().sum_horizontal().item() == 0
    pairs = {
        "B2−B1": ("weekly_B2", "weekly_B1"),
        "B1−B0": ("weekly_B1", "weekly_B0"),
        "B2−B0": ("weekly_B2", "weekly_B0"),
    }
    for p in ["all", "strict", "daily"]:
        for b in ["B0", "B1", "B2"]:
            pairs[p + " " + b] = (p + "_" + b, "weekly_" + b)
    delta = pivot.select(
        "visitor",
        "week",
        *[(pl.col(a) - pl.col(b)).alias(k) for k, (a, b) in pairs.items()],
    )
    ci = interval(delta, list(pairs))
    hits = weekly.pivot(on="model", index=KEY, values="recall")
    unique = {
        b: hits.filter((pl.col(b) > 0) & (pl.col(other) == 0)).height
        for b, other in [("B1", "B2"), ("B2", "B1")]
    }
    unique["union"] = hits.filter((pl.col("B1") > 0) | (pl.col("B2") > 0)).height
    report = {
        "overall": overall,
        "visitor_count": pivot["visitor"].n_unique(),
        "intervals": ci,
        "exclusive": unique,
        "weekly": aggregate(weekly, ["week", "model"]),
        "fold": aggregate(
            weekly.with_columns(((pl.col("week") + 1) // 2).alias("fold")),
            ["fold", "model"],
        ),
        "segments": aggregate(weekly, ["segment", "model"]),
        "leave_one_out": [
            delta.filter(pl.col("week") != w)
            .drop("week", "visitor")
            .mean()
            .to_dicts()[0]
            for w in range(1, 7)
        ],
    }
    (R / "baseline.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    compare()
