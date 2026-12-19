"""Reconstruct prior four training weeks, then replay source ranks for archived H."""

import sys

import numpy as np
import polars as pl
from recsys.baseline import load
from recsys.history import histories
from recsys.slices import CUT, DAY, GAP, ROOT, START

from recsys.retrieve import SIZE, evaluate


def earlier():
    from chdb import session

    db = session.Session("data/chdb")
    assert int(str(db.query("SELECT max(anchor) FROM rr.sessions", "TSV"))) < CUT
    db.query(f"""SELECT visitorid,anchor,itemid,past,arraySort(arrayFilter(i -> i!=itemid,next_items)) AS truth
    FROM rr.sessions WHERE width=1 AND anchor>={START - 28 * DAY} AND anchor<{START - GAP}
    ORDER BY anchor,visitorid INTO OUTFILE '{(ROOT / "ltr_history.parquet").resolve()}' TRUNCATE FORMAT Parquet""")
    db.close()
    for week in range(-4, 0):
        w = START + week * 7 * DAY
        v = load("views").filter(pl.col("d") < w // DAY)
        cat = (
            v.group_by("itemid")
            .agg(
                *[
                    pl.col("n")
                    .filter(pl.col("d") >= w // DAY - days)
                    .sum()
                    .alias("views" + str(days))
                    for days in [7, 28]
                ]
            )
            .with_columns(available=pl.lit(None))
        )
        cat.write_parquet(ROOT / f"catalog{week}.parquet")
        load("examples").filter(pl.col("anchor") < w - GAP).group_by(
            "itemid", "dst"
        ).len("n").write_parquet(ROOT / f"edges{week}.parquet")


def dense(pairs):
    arr = np.zeros(SIZE + 1, dtype=np.int32)
    for i, n in pairs:
        arr[i] = int(n)
    return arr


def feature_matrix(ids, current, h, past, raw, c, p1, p7, p28):
    cc = c[ids]
    same = (cc == c[current, None]) & (cc != 0)
    seen = np.zeros_like(ids)
    freq = np.zeros_like(ids)
    for j in reversed(range(h.shape[1])):
        seen[ids == h[:, j, None]] = j + 1
        freq += (cc == c[h[:, j, None]]) & (cc != 0)
    ranks = raw[:, :5]
    features = {
        "H_rank": np.broadcast_to(np.arange(1, 101), ids.shape),
        "votes": (ranks > 0).sum(1),
        "rrf": np.where(ranks > 0, 1 / (60 + ranks), 0).sum(1),
    }
    for j, name in enumerate(["B1", "B2", "KNN", "ALS", "TT"]):
        features[name + "_inv"] = 1 / np.where(ranks[:, j] > 0, ranks[:, j], np.inf)
        features[name + "_missing"] = ranks[:, j] == 0
    features.update(
        transitions=np.log1p(raw[:, 5]),
        in_stock=raw[:, 6],
        als_score=raw[:, 7],
        tt_score=raw[:, 8],
        views1=np.log1p(p1[ids]),
        views7=np.log1p(p7[ids]),
        views28=np.log1p(p28[ids]),
        trend=(1 + p7[ids]) / (1 + p28[ids]),
        same_cat=same,
        known_cat=cc > 0,
        cat_freq=freq,
        repeat=seen > 0,
        recency=1 / (1 + seen),
        past=np.broadcast_to(np.log1p(past)[:, None], ids.shape),
    )
    return features


class Collector:
    def __init__(self, w, variant=""):
        self.variant = variant
        self.week = w
        self.archive = None if w < 0 or variant else load(f"hybrid{w}")
        self.ids = []
        self.rows = []
        self.changed = 0

    def add(self, r, ids, sources, counts, flags, als, u, tt, user, base=None):
        assert r == len(self.ids)
        if self.archive is not None:
            saved = self.archive["hybrid"][int(r)].to_list()
            self.changed += int(ids != saved)
            ids = saved
        assert len(set(ids)) == 100
        self.ids.append(ids)
        features = []
        for name in ["B1", "B2", "KNN", "ALS", "TT"]:
            rank = {i: j for j, i in enumerate(sources[name], 1)}
            features.append([rank.get(i, 0) for i in ids])
        features.extend(
            [
                [counts.get(i, 0) for i in ids],
                [int(flags.get(i) == "1") for i in ids],
                als[ids] @ u,
                tt[ids] @ user,
            ]
        )
        self.rows.append(np.asarray(features, np.float32))

    def save(self, q, cat, categories):
        if self.archive is not None:
            assert np.array_equal(q["visitorid"], self.archive["visitor"])
            assert np.array_equal(q["anchor"], self.archive["anchor"])
        ids = np.asarray(self.ids, np.int32)
        h = histories(load("ticks"), q)
        current = q["itemid"].to_numpy()
        d = (START // DAY) + 7 * self.week
        p1 = dense(
            load("views").filter(pl.col("d") == d - 1).select("itemid", "n").iter_rows()
        )
        p7, p28 = [
            dense(cat.select("itemid", col).iter_rows())
            for col in ["views7", "views28"]
        ]
        c = dense((i, int(label) + 1) for i, label in categories.items())
        features = feature_matrix(
            ids, current, h, q["past"].to_numpy(), np.stack(self.rows), c, p1, p7, p28
        )
        y = np.zeros_like(ids, dtype=np.uint8)
        for j, truth in enumerate(q["truth"].to_list()):
            for i in truth:
                y[j] |= ids[j] == i
        X = np.stack(
            list(features.values()), axis=-1, dtype=np.float32, casting="unsafe"
        )
        assert np.isfinite(X).all()
        group = q.select(
            "visitorid", "anchor", "past", pl.col("truth").list.len().alias("ntruth")
        )
        if self.variant:
            if self.variant == "context":
                X[:, :, 23:] = 0
            assert group.equals(load(f"groups{self.week}"))
            idx = ids.argsort(axis=1)
            for name, val in [
                ("x", np.take_along_axis(X, idx[:, :, None], axis=1)),
                ("ids", np.take_along_axis(ids, idx, axis=1)),
                ("y", np.take_along_axis(y, idx, axis=1)),
            ]:
                np.save(ROOT / f"{self.variant}{name}{self.week}.npy", val)
            return
        group.write_parquet(ROOT / f"groups{self.week}.parquet")
        np.savez_compressed(
            ROOT / f"ltr{self.week}.npz",
            x=X,
            ids=ids,
            y=y,
            names=list(features),
            changed=self.changed,
        )
        print(
            "feature week",
            self.week,
            X.shape,
            "changed",
            self.changed,
            "hits",
            y.any(1).sum(),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "earlier":
        earlier()
    else:
        week = int(sys.argv[1])
        evaluate(week, collector=Collector(week))
