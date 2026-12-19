"""One process per fold/model to isolate RSS and keep all 100 candidates together."""

import gc
import hashlib
import json
import resource
import sys
import time

import numpy as np
import polars as pl

from recsys.slices import DAY, GAP, ROOT, START

OUT = ROOT / "rank"
MODELS = ["P0", "P1", "L", "X", "C"]
CHECKPOINTS = [8, 16, 24, 32, 40, 48]
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, DISCOUNT.cumsum()]


def ranking(score, ids):
    return np.lexsort((ids, -score), axis=1)


def quality(order, y, nt):
    hits = np.take_along_axis(y, order[:, :10], axis=1)
    return (hits @ DISCOUNT) / IDEAL[np.minimum(nt, 10)], hits.any(1)


def eligible(y, anchor, cut):
    return (anchor < cut - GAP) & y.any(1) & (y.sum(1) < y.shape[1])


def build(w):
    OUT.mkdir(exist_ok=True)
    file = np.load(ROOT / f"ltr{w}.npz")
    group = pl.read_parquet(ROOT / f"groups{w}.parquet")
    ids = file["ids"]
    idx = ids.argsort(axis=1)
    ids = np.take_along_axis(ids, idx, axis=1)
    y = np.take_along_axis(file["y"], idx, axis=1)
    if not (np.all(np.diff(ids, axis=1) > 0)):
        raise ValueError("Candidates must be strictly increasing by ID")
    x = np.take_along_axis(file["x"], idx[:, :, None], axis=1)
    if w >= 0:
        ref = pl.read_parquet(ROOT / f"hybrid{w}.parquet")
        if not (
            np.array_equal(
                np.take_along_axis(ids, x[:, :, 0].argsort(1), axis=1),
                np.array(ref["hybrid"].to_list()),
            )
        ):
            raise ValueError("Hybrid order differs from archive")
    digest = hashlib.sha256()
    for a in [group["visitorid"], group["anchor"], ids, y]:
        digest.update(np.asarray(a).tobytes())
    for name, val in [("x", x), ("y", y), ("ids", ids)]:
        np.save(OUT / f"{name}{w}.npy", val)
    meta = {
        "week": w,
        "sha256": digest.hexdigest(),
        "queries": len(ids),
        "features": file["names"].tolist(),
        "replayed_lists_different": int(file["changed"]),
    }
    (OUT / f"week{w}.json").write_text(json.dumps(meta))
    print(w, len(ids), meta["replayed_lists_different"], flush=True)


def read(w):
    g = pl.read_parquet(ROOT / f"groups{w}.parquet")
    arrays = [
        np.load(OUT / f"{name}{w}.npy", mmap_mode="r") for name in ["x", "y", "ids"]
    ]
    return (*arrays, g)


def dataset(weeks, cut=None):
    chunks = []
    for w in weeks:
        x, y, ids, g = read(w)
        mask = (
            eligible(y, g["anchor"].to_numpy(), cut) if cut is not None else slice(None)
        )
        chunks.append((x[mask], y[mask], ids[mask], g["ntruth"].to_numpy()[mask]))
    arr, labels, items, nt = [np.concatenate(z) for z in zip(*chunks, strict=True)]
    return arr.reshape(-1, arr.shape[-1]), labels, items, nt


def fit(key, x, y, rounds, seed=42):
    labels = y.ravel()
    if key == "P0":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=150, tol=1e-6, random_state=42),
        ).fit(x, labels)
    if key == "C":
        from catboost import CatBoostRanker

        model = CatBoostRanker(
            loss_function="YetiRank:mode=NDCG;top=10;permutations=1",
            iterations=rounds,
            depth=5,
            learning_rate=0.12,
            random_seed=42,
            thread_count=4,
            bootstrap_type="No",
            border_count=63,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x, labels, group_id=np.repeat(np.arange(len(y)), 100))
        return model
    import lightgbm as lgb

    params = {
        "objective": {"P1": "binary", "L": "lambdarank", "X": "rank_xendcg"}[key],
        "learning_rate": 0.12,
        "num_leaves": 24,
        "max_depth": 6,
        "min_data_in_leaf": 100,
        "max_bin": 63,
        "verbosity": -1,
        "num_threads": 4,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
    }
    if key == "L":
        params["lambdarank_truncation_level"] = 13
    data = lgb.Dataset(x, label=labels, group=None if key == "P1" else [100] * len(y))
    return lgb.train(params, data, num_boost_round=rounds)


def predict(model, key, x, start=0, size=None):
    if key == "C":
        return model.predict(
            x,
            ntree_start=start,
            ntree_end=0 if size is None else start + size,
            thread_count=1,
        )
    if key == "P0":
        return model.decision_function(x)
    return model.predict(
        x, start_iteration=start, num_iteration=size, num_threads=1, raw_score=True
    )


def tune(key, w):
    # The final training week is internal validation. Include search misses.
    bound = START + 7 * DAY * (w - 1)
    x, y, _, _ = dataset(range(w - 4, w - 1), bound)
    model = fit(key, x, y, CHECKPOINTS[-1])
    del x, y
    x, y, ids, nt = dataset([w - 1])
    g = read(w - 1)[-1]
    mask = g["anchor"].to_numpy() < bound + 7 * DAY - GAP
    score = np.zeros(y.shape)
    curve = []
    for end in CHECKPOINTS:
        score += predict(model, key, x, end - 8, 8).reshape(y.shape)
        curve.append(float(quality(ranking(score, ids), y, nt)[0][mask].mean()))
    return CHECKPOINTS[int(np.argmax(curve))], curve


def run(f, key):
    w = f * 2
    t = time.perf_counter()
    rounds, curve = tune(key, w) if key != "P0" else (0, [])
    gc.collect()
    tune_s = time.perf_counter() - t
    x, y, ids, _nt = dataset(range(w - 4, w), START + w * 7 * DAY)
    h = hashlib.sha256()
    for arr in [ids, y, x]:
        h.update(memoryview(arr))
    meta = {
        "train_groups": len(y),
        "train_hash": h.hexdigest(),
        "rounds": rounds,
        "curve": curve,
        "tune_s": tune_s,
    }
    print(f, key, meta, flush=True)
    t = time.perf_counter()
    model = fit(key, x, y, rounds)
    meta["fit_s"] = time.perf_counter() - t
    if f == 2:
        import joblib

        joblib.dump(model, OUT / f"{key}.local.joblib")
    del x, y, ids
    gc.collect()
    for week in [w, w + 1]:
        x, _y, ids, _g = read(week)
        scores = np.concatenate(
            [
                predict(model, key, b.reshape(-1, b.shape[-1])).reshape(len(b), 100)
                for b in np.array_split(x, 20)
            ]
        )
        if not (np.isfinite(scores).all()):
            raise ValueError("Non-finite predictions")
        np.save(OUT / f"{key}{week}.npy", scores)
    sample = np.random.default_rng(42).integers(len(x), size=320)
    timings = []
    for i in sample:
        b = x[i]
        t = time.perf_counter_ns()
        ranking(predict(model, key, b)[None, :], ids[i : i + 1])
        timings.append((time.perf_counter_ns() - t) / 1e6)
    meta["p95_ms"] = float(np.percentile(timings[20:], 95))
    meta["rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (OUT / f"{key}-fold{f}.json").write_text(json.dumps(meta))
    print("done", f, key, meta["fit_s"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(int(sys.argv[2]))
    else:
        run(int(sys.argv[1]), sys.argv[2])
