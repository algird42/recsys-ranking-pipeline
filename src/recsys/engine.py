"""One resident snapshot. Never consult future data or a live database."""

from collections import defaultdict
from pathlib import Path

import faiss
import lightgbm as lgb
import numpy as np
from recsys.evaluation import Baselines
from recsys.online_features import feature_matrix, fuse

from recsys.release import FEATURES, verify


class EmptyCatalog(Exception):
    pass


def locate(keys, i):
    if i is None:
        return None
    j = int(np.searchsorted(keys, i))
    return j if j < len(keys) and int(keys[j]) == i else None


class Engine:
    def __init__(self, folder, key="X"):
        folder = Path(folder)
        self.release = folder.name
        self.meta = verify(folder)
        self.day = self.meta["snapshot_ms"]
        if key not in ("L", "X"):
            raise ValueError("unknown model")
        self.key = key
        self.model = lgb.Booster(model_file=str(folder / (key + ".txt")))
        if self.model.num_feature() != len(FEATURES):
            raise ValueError("feature mismatch")
        with np.load(folder / "bundle.npz", allow_pickle=False) as archive:
            self.data = d = {k: archive[k] for k in archive.files}
        self.size = n = len(d["als"])
        if (
            d["tt"].shape != (n, 32)
            or d["als"].shape != (n, 32)
            or any(len(d[k]) != n + 1 for k in ["p1", "p7", "p28", "cat", "flags"])
        ):
            raise ValueError("dictionary mismatch")
        for k in ["pool", "known", "visitors"]:
            if np.any(d[k][1:] <= d[k][:-1]):
                raise ValueError("unsorted dictionary")
        if (
            len(d["offsets"]) != len(d["known"]) + 1
            or d["offsets"][-1] != len(d["neighbours"])
            or len(d["past"]) != len(d["visitors"])
            or d["history"].shape != (len(d["past"]), 12)
            or not np.isin(d["pool"], d["known"]).all()
            or (d["known"] >= n).any()
            or d["cat"].max() >= len(d["genre.weight"])
        ):
            raise ValueError("invalid artifact mapping")
        self.pool = set(d["pool"].tolist())
        self.edges = defaultdict(dict)
        for a, b, count in d["edges"].tolist():
            self.edges[a][b] = count
        self.cats = {int(i): int(d["cat"][i]) for i in np.flatnonzero(d["cat"])}
        self.base = Baselines(
            self.pool,
            self.cats,
            {i: int(d["p7"][i]) for i in self.pool},
            {i: int(d["p28"][i]) for i in self.pool},
            self.edges,
        )
        self.gram = d["als"].T @ d["als"] + 0.1 * np.eye(32, dtype=np.float32)
        faiss.omp_set_num_threads(1)
        self.index = {}
        for name in ["tt", "als"]:
            ids = d["pool"][np.any(d[name][d["pool"]] != 0, axis=1)]
            idx = faiss.IndexFlatIP(32)
            idx.add(d[name][ids])
            self.index[name] = (ids, idx)
        self.fault = None  # local test harness only, never configurable over HTTP

    def lookup(self, name, v, a):
        if self.fault == "index":
            raise RuntimeError("index unavailable")
        ids, index = self.index[name]
        if not len(ids):
            raise RuntimeError("empty index")
        scores, pos = index.search(v.reshape(1, -1), min(101, len(ids)))
        candidates = ids[pos[0]]
        return [
            i
            for i in candidates[np.lexsort((candidates, -scores[0]))].tolist()
            if i != a
        ][:100]

    def encode(self, a, h):
        d = self.data
        ids = np.r_[a, h] + 1
        z = np.column_stack(
            [d["embedding.weight"][ids], d["genre.weight"][d["cat"][ids - 1]]]
        )
        z[ids == 0] = 0
        x = np.r_[z[0], z[1:].sum(0) / np.float32(max(1, np.count_nonzero(ids[1:])))]
        x = np.maximum(0, d["query.0.weight"] @ x + d["query.0.bias"])
        x = d["query.2.weight"] @ x + d["query.2.bias"]
        return x / max(np.linalg.norm(x), 1e-12)

    def recommend(self, a, visitor, events, k, *, history_count=None):
        d = self.data
        if not self.pool:
            raise EmptyCatalog
        j = locate(d["visitors"], visitor)
        prefix = [] if j is None else d["history"][j].tolist()
        h = np.array((events + prefix + [-1] * 12)[:12], dtype=np.int64)
        h[h >= self.size] = -1
        past = (len(events) if history_count is None else history_count) + (
            0 if j is None else int(d["past"][j])
        )
        seen = np.unique(h[h >= 0])
        b0 = self.base.recommend("B0", a)
        if not b0:
            raise EmptyCatalog

        def finish(ids, mode, reason=None, sources=None):
            top = ids[:k]
            if not top:
                raise EmptyCatalog
            if len(set(top)) != len(top) or a in top or not self.pool.issuperset(top):
                raise ValueError("catalog invariant")
            return dict(
                release=self.release,
                catalog_ms=self.day,
                model=self.key,
                mode=mode,
                reason=reason,
                als_active=bool(sources and sources["ALS"]),
                items=[
                    dict(
                        itemid=i,
                        sources=[s for s, lst in (sources or {}).items() if i in lst]
                        or [mode if mode in ("B2", "B0") else "B0"],
                    )
                    for i in top
                ],
            )

        if a >= self.size or (locate(d["known"], a) is None and a not in self.cats):
            return finish(b0, "B0", "unknown_item")
        b2 = self.base.recommend("B2", a)
        edges = self.edges.get(a, {})
        local = [i for i in b2 if i in edges]
        if len(b0) < 100:
            return finish(b0, "B0", "small_catalog")
        u = np.zeros(32, dtype=np.float32)
        if j is not None and np.any(d["als"][seen]):
            y = d["als"][np.union1d(seen, [a])]
            u = np.linalg.solve(self.gram + 9 * (y.T @ y), 10 * y.sum(0))
        v = self.encode(a, h)
        try:
            tt = self.lookup("tt", v, a)
            al = self.lookup("als", u, a) if u.any() else []
        except (RuntimeError, ValueError):
            return finish(
                b2 if local else b0,
                "B2" if local else "B0",
                "index_unavailable",
                {"B2": local, "ALS": []},
            )
        loc = locate(d["known"], a)
        knn = (
            []
            if loc is None
            else d["neighbours"][slice(*d["offsets"][loc : loc + 2])].tolist()
        )
        sources = {
            "B1": [
                i
                for i in self.base.recommend("B1", a)
                if a in self.cats and self.cats.get(i) == self.cats[a]
            ],
            "B2": local,
            "KNN": knn,
            "ALS": al,
            "TT": tt,
        }
        ids = list(dict.fromkeys(fuse(sources.values()) + b0))[:100]
        raw = []
        for values in sources.values():
            ranks = {i: r for r, i in enumerate(values, 1)}
            raw.append([ranks.get(i, 0) for i in ids])
        raw.extend(
            [
                [edges.get(i, 0) for i in ids],
                d["flags"][ids],
                d["als"][ids] @ u,
                d["tt"][ids] @ v,
            ]
        )
        items = np.array(ids)
        feats = feature_matrix(
            items[None, :],
            np.array([a]),
            h[None, :],
            np.array([past]),
            np.asarray(raw, np.float32)[None, :, :],
            d["cat"],
            d["p1"],
            d["p7"],
            d["p28"],
        )
        if list(feats) != FEATURES:
            raise ValueError("feature order mismatch")
        x = np.stack(list(feats.values()), axis=-1, dtype=np.float32, casting="unsafe")[
            0
        ]
        try:
            if self.fault == "ranker":
                raise RuntimeError("ranker unavailable")
            scores = self.model.predict(x, num_threads=1, raw_score=True)
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite scores")
        except (RuntimeError, ValueError, lgb.basic.LightGBMError):
            return finish(ids, "H", "ranker_unavailable", sources)
        return finish(
            items[np.lexsort((items, -scores))].tolist(), "ranked", sources=sources
        )
