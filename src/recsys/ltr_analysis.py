"""Audit identical inputs and evaluate complete held-out development groups."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from recsys.baseline import load
from recsys.compare import interval
from recsys.windows import segment

from recsys.ltr import IDEAL, MODELS, OUT, quality, ranking, read

ALL = ["H", *MODELS]
REPORT = Path("reports")


def summarize(df, bootstrap=False):
    out = {
        "n": df.height,
        "visitors": df["visitor"].n_unique(),
        "hits": int(df["found"].sum()),
        "recall": df["recall"].mean(),
        "oracle": df["ideal"].mean(),
    }
    for key in ALL:
        out[key] = {
            "ndcg": df[key].mean(),
            "hr": df[key + "_hr"].mean(),
            "conditional": df.filter("found")[key].mean(),
            "gained": df.filter(pl.col(key + "_hr") & ~pl.col("H_hr")).height,
            "lost": df.filter(~pl.col(key + "_hr") & pl.col("H_hr")).height,
        }
    for v in ["noTT", "context"]:
        out[v] = {"ndcg": df[v].mean(), "recall": df[v + "_recall"].mean()}
    if bootstrap:
        diff = {
            a + "-" + b: pl.col(a) - pl.col(b)
            for a, b in [
                ("L", "P1"),
                ("L", "noTT"),
                ("L", "context"),
                ("L", "H"),
                ("L", "X"),
                ("L", "C"),
                ("L", "P0"),
                ("P0", "H"),
                ("P1", "H"),
                ("X", "H"),
                ("C", "H"),
            ]
        }
        out["ci"] = interval(df.select("visitor", **diff), list(diff))
    return out


def evaluate():
    timings = [
        {k: json.loads((OUT / f"{k}-fold{f}.json").read_text()) for k in MODELS}
        for f in range(3)
    ]
    for t in timings:
        assert len({v["train_hash"] for v in t.values()}) == 1
    manifest = [json.loads((OUT / f"week{w}.json").read_text()) for w in range(-4, 6)]
    assert len({tuple(r["features"]) for r in manifest}) == 1
    coverage = []
    frames = []
    examples = []
    for w in range(6):
        x, y, ids, g = read(w)
        nt = g["ntruth"].to_numpy()
        hit = y.sum(1)
        ncat = json.loads(Path("reports/exposure.json").read_text())["weekly"]
        size = next(
            row["catalog"]
            for row in ncat
            if row["week"] == w + 1 and row["policy"] == "daily"
        )
        a = {
            "visitor": g["visitorid"],
            "week": np.repeat(w + 1, len(g)),
            "segment": [segment(n) for n in g["past"]],
            "found": hit > 0,
            "recall": hit / nt,
            "ideal": IDEAL[np.minimum(hit, 10)] / IDEAL[np.minimum(nt, 10)],
        }
        cv = {}
        old = load(f"retrieval{w}")
        assert np.allclose(old["H_recall"].to_numpy(), a["recall"])
        for key in ALL:
            scores = -x[:, :, 0] if key == "H" else np.load(OUT / f"{key}{w}.npy")
            order = ranking(scores, ids)
            assert np.array_equal(np.take_along_axis(y, order, axis=1).sum(1), hit)
            a[key], a[key + "_hr"] = quality(order, y, nt)
            cv[key] = (
                len(np.unique(np.take_along_axis(ids, order[:, :10], axis=1))) / size
            )
            if key == "H":
                assert np.allclose(a[key], old["H_ndcg"].to_numpy())
            if key == "L" and w == 0:
                for gained in [True, False]:
                    rows = np.flatnonzero(
                        (a["L_hr"] == gained) & (a["H_hr"] != gained) & (nt == 1)
                    )
                    i = rows[0]
                    j = int(np.argmax(y[i]))
                    examples.append(
                        {
                            "history": a["segment"][i],
                            "before": int(x[i, j, 0]),
                            "after": int(np.where(order[i] == j)[0][0]) + 1,
                            "votes": int(x[i, j, 1]),
                            "category": int(x[i, j, 21]),
                            "repeat": int(x[i, j, 24]),
                        }
                    )
        for v in ["noTT", "context"]:
            reduced = np.load(OUT / f"{v}{w}.npz")
            a[v] = reduced["ndcg"]
            a[v + "_recall"] = reduced["recall"]
        assert np.allclose(old["H-noTT_recall"].to_numpy(), a["noTT_recall"])
        coverage.append(cv)
        frames.append(pl.DataFrame(a))
    df = pl.concat(frames)
    assert df.height == 78810 and df["visitor"].n_unique() == 67047
    data = {
        "timing": timings,
        "inputs": manifest,
        "coverage": coverage,
        "examples": examples,
        "overall": summarize(df, True),
        "segments": {
            s: summarize(df.filter(pl.col("segment") == s), True)
            for s in ["0", "1–5", "6–20", "21+"]
        },
        "weeks": [summarize(d) for d in frames],
        "folds": [summarize(pl.concat(frames[i : i + 2])) for i in [0, 2, 4]],
    }
    data["leave_week_out"] = [
        summarize(df.filter(pl.col("week") != w)) for w in range(1, 7)
    ]
    (REPORT / "ltr.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    evaluate()
