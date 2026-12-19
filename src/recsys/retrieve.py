"""One independent walk-forward run per week, daily availability, no holdout."""

import json
import resource
import sys
import time
from collections import defaultdict

import numpy as np
import polars as pl
from recsys.baseline import load
from recsys.evaluation import Baselines, metrics
from recsys.sources import bm25, fit_als, fold_in, fuse, interactions, nearest, search

from recsys.history import histories
from recsys.slices import DAY, GAP, ROOT, START

SIZE = 500000
MODELS = ["B1", "B2", "KNN", "ALS", "TT", "H", "H12", "H-noTT", "H-noALS", "H-noKNN"]


def prepare(
    week, seed, capture=None, skip_tower=False, *, reader=load, all_sessions=False
):
    start = START + week * 7 * DAY
    ticks = reader("ticks")
    q = reader("queries" if week >= 0 else "ltr_history").filter(
        pl.col("anchor").is_between(start, start + 7 * DAY, closed="left")
        & (pl.lit(all_sessions) | (pl.col("truth").list.len() > 0))
    )
    h = histories(ticks, q)
    if not (
        np.array_equal((h >= 0).sum(1), np.minimum(q["past"].to_numpy(), h.shape[1]))
    ):
        raise ValueError("History length mismatch")
    current = q["itemid"].to_numpy().astype("int64")
    cat = reader(f"catalog{week}")
    categories = dict(
        reader("updates")
        .filter((pl.col("property") == "categoryid") & (pl.col("d") < start // DAY))
        .select("itemid", "v")
        .iter_rows()
    )
    profile = {}

    def mark(name, t):
        profile[name] = round(time.perf_counter() - t, 3)
        print(week, name, profile[name], flush=True)

    t = time.perf_counter()
    x = interactions(ticks, start, SIZE)
    knn = nearest(bm25(x), current)
    mark("knn", t)
    t = time.perf_counter()
    als = fit_als(x, seed)
    u = fold_in(als, h, current)
    mark("als", t)
    if skip_tower:
        return (
            q,
            cat,
            categories,
            knn,
            als,
            u,
            np.zeros((SIZE, 1), np.float32),
            np.zeros((len(q), 1), np.float32),
            profile,
        )
    from recsys.towers import train

    t = time.perf_counter()
    examples = reader("examples").filter(pl.col("anchor") < start - GAP)
    prefix = histories(ticks, examples)
    c = np.zeros(SIZE + 1, dtype="int64")
    for item, label in categories.items():
        c[item + 1] = int(label) + 1
    vec, users, profile["loss"] = train(examples, prefix, c, current, h, seed, capture)
    mark("tt", t)
    profile["examples"] = examples.height
    return q, cat, categories, knn, als, u, vec, users, profile


def evaluate(week, seed=42, collector=None):
    q, cat, categories, knn, als, u, vec, users, profile = prepare(
        week, seed, skip_tower=getattr(collector, "reduced", False)
    )
    start = START // DAY + week * 7
    known = dict(cat.select("itemid", "available").iter_rows())
    p7 = dict(cat.select("itemid", "views7").iter_rows())
    p28 = dict(cat.select("itemid", "views28").iter_rows())
    edges = defaultdict(dict)
    for i, j, n in load(f"edges{week}").iter_rows():
        edges[i][j] = n
    changes = load("updates").filter(
        (pl.col("property") == "available") & pl.col("d").is_between(start, start + 6)
    )
    views = load("views").filter(pl.col("d").is_between(start, start + 6))
    # Keep flags for products without any views yet.
    flags = dict(
        load("updates")
        .filter((pl.col("property") == "available") & (pl.col("d") < start))
        .select("itemid", "v")
        .iter_rows()
    )
    trained = [np.any(f != 0, axis=1) for f in [als, vec]]
    records = []
    candidates = []
    exposure = {m: set() for m in MODELS}
    eligible_week = set()
    times = [0.0, 0.0]
    for day in range(start, start + 7):
        if day > start:
            flags.update(
                changes.filter(pl.col("d") == day - 1).select("itemid", "v").iter_rows()
            )
            known.update(
                dict.fromkeys(views.filter(pl.col("d") == day - 1)["itemid"].to_list())
            )
        eligible = {i for i in known if flags.get(i) != "0"}
        eligible_week.update(eligible)
        pool = np.array(sorted(eligible))
        system = Baselines(eligible, categories, p7, p28, edges)
        rows = np.flatnonzero(q["anchor"].to_numpy() // DAY == day)
        results = []
        for j, (factors, profiles) in enumerate([(als, u), (vec, users)]):
            t = time.perf_counter()
            results.append(search(factors, pool[trained[j][pool]], profiles[rows]))
            times[j] += time.perf_counter() - t
        for n, r in enumerate(rows):
            visitor, t, a, past, truth = q.row(int(r))
            b1, b2 = [system.recommend(m, a) for m in ["B1", "B2"]]
            base = system.recommend("B0", a)

            def valid(ids, a=a, eligible=eligible):
                return [i for i in ids if i != a and i in eligible][:100]

            k = valid(knn[a])
            al = valid(results[0][n])
            tt = valid(results[1][n])
            # Do not let repeated global padding swamp personalized votes.
            sources = {
                "B1": [
                    i
                    for i in b1
                    if a in categories and categories.get(i) == categories[a]
                ],
                "B2": [i for i in b2 if i in edges.get(a, {})],
                "KNN": k,
                "ALS": al,
                "TT": tt,
            }

            def fill(ids, base=base):
                return list(dict.fromkeys(ids + base))[:100] if len(ids) < 100 else ids

            pred = {
                "B1": b1,
                "B2": b2,
                "KNN": fill(k),
                "ALS": al if al else b2,
                "TT": tt,
            }
            # Evaluate all ablations from exactly the same raw source lists.
            for m, drop in [
                ("H", ()),
                ("H12", ("KNN", "TT", "ALS")),
                ("H-noTT", ("TT",)),
                ("H-noALS", ("ALS",)),
                ("H-noKNN", ("KNN",)),
            ]:
                if collector is not None and m != "H":
                    continue
                pred[m] = fill(
                    fuse([v for name, v in sources.items() if name not in drop])
                )
            if collector is not None:
                collector.add(
                    r,
                    pred["H"],
                    sources,
                    edges.get(a, {}),
                    flags,
                    als,
                    u[r],
                    vec,
                    users[r],
                    base,
                )
                continue
            rec = [visitor, t, week + 1, past, bool(al), bool(k)]
            for m in MODELS:
                ranking = pred[m]
                if not (
                    len(ranking) == 100
                    and a not in ranking
                    and eligible.issuperset(ranking)
                ):
                    raise ValueError("Invalid retrieval candidates")
                exposure[m].update(ranking[:10])
                rec.extend(metrics(ranking, truth))
            union = set().union(*sources.values())
            rec.append(len(union.intersection(truth)) / len(truth))
            records.append(rec)
            candidates.append(pred["H"])
    if collector is not None:
        collector.save(q, cat, categories)
        return
    profile.update(
        search_seconds=times,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        coverage={m: len(s) / len(eligible_week) for m, s in exposure.items()},
    )
    columns = (
        ["visitor", "anchor", "week", "past", "als_active", "knn_active"]
        + [m + "_" + k for m in MODELS for k in ["ndcg", "hr", "recall", "oracle"]]
        + ["union"]
    )
    scores = pl.DataFrame(
        records, orient="row", schema=columns, infer_schema_length=None
    )
    # Exact parity with the daily controls from stage 2, per request.
    for m in ["B1", "B2"]:
        ref = load(f"scores{week}").filter(
            (pl.col("policy") == "daily") & (pl.col("model") == m)
        )
        check = scores.join(ref, on=["visitor", "anchor"], validate="1:1")
        if not (check.height == ref.height == scores.height):
            raise ValueError("Baseline join dropped or duplicated queries")
        for metric in ["ndcg", "hr", "recall"]:
            if not (check[metric].equals(check[m + "_" + metric])):
                raise ValueError(
                    (m, metric, (check[metric] != check[m + "_" + metric]).sum())
                )
    scores.write_parquet(ROOT / f"retrieval{week}.parquet")
    scores.select("visitor", "anchor").with_columns(
        pl.Series("hybrid", candidates, dtype=pl.List(pl.UInt32))
    ).write_parquet(ROOT / f"hybrid{week}.parquet")
    (ROOT / f"profile{week}.json").write_text(json.dumps(profile))
    print("done", week, profile, flush=True)


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))
