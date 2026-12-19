"""Small self-contained contract fixture. Its metrics have no business meaning."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from recsys.release import FEATURES, publish


def build(root):
    rng = np.random.default_rng(42)
    n = 256

    def normal(*shape):
        return rng.normal(size=shape).astype(np.float32)

    ids = np.arange(n, dtype="int32")
    cat = np.r_[ids % 8 + 1, 0]
    pool = ids[ids % 9 != 0]
    neighbours = np.stack([np.roll(pool[pool != i], i)[:20] for i in ids])
    arrays = dict(
        pool=pool,
        known=ids,
        neighbours=neighbours.ravel(),
        offsets=np.arange(n + 1) * 20,
        flags=np.ones(n + 1),
        edges=np.array([[1, 2, 20], [1, 3, 7], [1, 9, 500], [2, 4, 5]]),
        cat=cat,
        p1=np.arange(n + 1),
        p7=np.arange(n + 1) * 7,
        p28=np.arange(n + 1) * 28,
        visitors=np.array([7]),
        past=np.array([2]),
        history=np.array([[3, 5] + [-1] * 10]),
        als=normal(n, 32),
        tt=normal(n, 32),
        **{
            "embedding.weight": normal(n + 1, 24),
            "genre.weight": normal(9, 16),
            "query.0.weight": normal(64, 80),
            "query.0.bias": normal(64),
            "query.2.weight": normal(32, 64),
            "query.2.bias": normal(32),
        },
    )
    models = {}
    x = normal(1000, len(FEATURES))
    for k, obj in [("L", "lambdarank"), ("X", "rank_xendcg")]:
        models[k] = lgb.train(
            dict(objective=obj, num_threads=1, verbosity=-1, seed=42),
            lgb.Dataset(x, label=(x[:, 1] > 1).astype(int), group=[100] * 10),
            num_boost_round=5,
        )
    return publish(root, arrays, models, 0, True)


def main():
    from fastapi.testclient import TestClient

    from recsys.api import create
    from recsys.engine import Engine

    folder = build(Path("artifacts/demo"))
    engine = Engine(folder)
    with TestClient(create(engine)) as client:
        for fault, anchor, mode in [
            (None, 1, "ranked"),
            ("ranker", 1, "H"),
            ("index", 1, "B2"),
            ("index", 3, "B0"),
            (None, 1, "ranked"),
        ]:
            engine.fault = fault
            result = client.post(
                "/v1/recommend", json=dict(itemid=anchor, visitorid=7, timestamp=100)
            ).json()
            assert result["mode"] == mode, result
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
