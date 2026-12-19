"""Reconstruct prior four training weeks, then replay source ranks for archived H."""

import sys

import numpy as np
import polars as pl
from recsys.baseline import load
from recsys.online_features import feature_matrix as feature_matrix

from recsys.history import histories
from recsys.retrieve import SIZE, evaluate
from recsys.slices import CUT, DAY, GAP, ROOT, START


def earlier():
    from chdb import session

    db = session.Session("data/chdb")
    if not (int(str(db.query("SELECT max(anchor) FROM rr.sessions", "TSV"))) < CUT):
        raise ValueError("Development sessions overlap the holdout")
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


class Collector:
    def __init__(self, w, variant=""):
        self.variant = variant
        self.week = w
        self.archive = None if w < 0 or variant else load(f"hybrid{w}")
        self.ids = []
        self.rows = []
        self.changed = 0

    def add(self, r, ids, sources, counts, flags, als, u, tt, user, base=None):
        if not (r == len(self.ids)):
            raise ValueError("Candidate rows out of order")
        if self.archive is not None:
            saved = self.archive["hybrid"][int(r)].to_list()
            self.changed += int(ids != saved)
            ids = saved
        if not (len(set(ids)) == 100):
            raise ValueError("Expected 100 distinct candidates")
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
            if not (np.array_equal(q["visitorid"], self.archive["visitor"])):
                raise ValueError("Visitor order changed")
            if not (np.array_equal(q["anchor"], self.archive["anchor"])):
                raise ValueError("Anchor order changed")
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
        if not (np.isfinite(X).all()):
            raise ValueError("Non-finite ranker features")
        group = q.select(
            "visitorid", "anchor", "past", pl.col("truth").list.len().alias("ntruth")
        )
        if self.variant:
            if self.variant == "context":
                X[:, :, 23:] = 0
            if not (group.equals(load(f"groups{self.week}"))):
                raise ValueError("Group keys changed")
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
