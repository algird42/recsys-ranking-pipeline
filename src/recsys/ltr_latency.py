"""Local in-process request path, without HTTP or disk. Run only on own model files."""

import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import faiss
import joblib
import numpy as np
import polars as pl
import torch
from recsys.baseline import load
from recsys.evaluation import Baselines
from recsys.history import histories
from recsys.slices import DAY, START
from recsys.sources import fuse

from recsys.ltr import MODELS, OUT, predict, ranking, read
from recsys.ltr_features import Collector, dense, feature_matrix
from recsys.retrieve import prepare


def benchmark():
    capture = []
    q, cat, cats, knn, als, _, tt, _, _ = prepare(5, 42, capture)
    tower = capture[0]
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    hist = histories(load("ticks"), q)
    day = START // DAY + 35
    flags = dict(cat.select("itemid", "available").iter_rows())
    pool = np.array(sorted(i for i, v in flags.items() if v != "0"))
    eligible = set(pool)
    edges = defaultdict(dict)
    for i, j, n in load("edges5").iter_rows():
        edges[i][j] = n
    p7, p28 = [
        dict(cat.select("itemid", col).iter_rows()) for col in ["views7", "views28"]
    ]
    system = Baselines(eligible, cats, p7, p28, edges)
    c = dense((i, int(v) + 1) for i, v in cats.items())
    pop = [
        dense(
            load("views")
            .filter(pl.col("d") == day - 1)
            .select("itemid", "n")
            .iter_rows()
        ),
        dense(p7.items()),
        dense(p28.items()),
    ]
    gram = als.T @ als + 0.1 * np.eye(32, dtype=np.float32)

    def create(f):
        ids = pool[np.any(f[pool] != 0, axis=1)]
        index = faiss.IndexFlatIP(32)
        index.add(f[ids])

        def lookup(vector, a):
            scores, pos = index.search(vector.reshape(1, -1), 101)
            candidates = ids[pos[0]]
            return [
                int(i)
                for i in candidates[np.lexsort((candidates, -scores[0]))]
                if i != a
            ][:100]

        return lookup

    ai, ti = create(als), create(tt)

    def request(a, h, past):
        prev = np.unique(h[h >= 0])
        u = np.zeros(32, dtype=np.float32)
        if np.any(als[prev]):
            y = als[np.union1d(prev, [a])]
            u = np.linalg.solve(gram + 9 * y.T @ y, 10 * y.sum(0))
        v = tower.users(torch.tensor([[a + 1, *(h + 1)]]))[0].numpy()
        sources = {
            "B1": [
                i
                for i in system.recommend("B1", a)
                if a in cats and cats.get(i) == cats[a]
            ],
            "B2": [i for i in system.recommend("B2", a) if i in edges[a]],
            "KNN": [i for i in knn[a] if i != a and i in eligible][:100],
            "ALS": ai(u, a) if u.any() else [],
            "TT": ti(v, a),
        }
        ids = list(dict.fromkeys(fuse(sources.values()) + system.recommend("B0", a)))[
            :100
        ]
        buf = Collector(-1)
        buf.add(0, ids, sources, edges[a], flags, als, u, tt, v)
        ids = np.asarray(ids)[None, :]
        feats = feature_matrix(
            ids,
            np.array([a]),
            h[None, :],
            np.array([past]),
            np.stack(buf.rows),
            c,
            *pop,
        )
        return ids, np.stack(
            list(feats.values()), axis=-1, dtype=np.float32, casting="unsafe"
        )[0]

    models = {k: joblib.load(OUT / f"{k}.local.joblib") for k in MODELS}
    rng = np.random.default_rng(42)
    rows = rng.choice(
        np.flatnonzero(q["anchor"].to_numpy() // DAY == day), 320, replace=False
    )
    times = {k: [] for k in MODELS}
    _x, _, original, _ = read(5)
    common = []
    with torch.inference_mode():
        for r in rows:
            _, _, a, past, _ = q.row(int(r))
            start = perf_counter_ns()
            ids, feats = request(a, hist[r], past)
            retrieval = perf_counter_ns() - start
            common.append(len(set(ids[0]) & set(original[r])))
            for key in rng.permutation(MODELS):
                begin = perf_counter_ns()
                order = ranking(predict(models[key], key, feats)[None, :], ids)
                ids[0, order[0, :10]]
                times[key].append((perf_counter_ns() - begin + retrieval) / 1e6)
    result = {
        "p95_ms": {k: float(np.percentile(v[20:], 95)) for k, v in times.items()},
        "mean_shared": float(np.mean(common[20:])),
        "exact": int(np.sum(np.array(common[20:]) == 100)),
    }
    print(result)
    Path("reports/ltr_latency.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    benchmark()
