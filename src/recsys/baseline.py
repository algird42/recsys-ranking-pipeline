import json
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl
from recsys.windows import segment

from recsys.evaluation import Baselines, allowed, ideal, loss, metrics
from recsys.slices import AUDIT, DAY, ROOT, START

MODELS = ["B0", "B1", "B2"]
POLICIES = ["weekly", "all", "strict", "daily"]


def load(name):
    return pl.read_parquet(ROOT / f"{name}.parquet")


def evaluate():
    queries = load("queries")
    assert queries.height == sum(r["valid"] for r in AUDIT["funnel"])
    assert queries.filter(pl.col("truth").list.len() > 0).height == sum(
        r["continued"] for r in AUDIT["funnel"]
    )
    updates = load("updates")
    views = load("views")
    known = set()
    avail, category = {}, {}
    exposure = []
    losses = defaultdict(Counter)
    statuses = Counter()
    for week in range(6):
        w = START // DAY + week * 7
        v = views.filter(pl.col("d") < w)

        def popular(window, v=v, w=w):
            return dict(
                v.filter(pl.col("d") >= w - window)
                .group_by("itemid")
                .agg(pl.col("n").sum())
                .iter_rows()
            )

        pop7, pop28 = popular(7), popular(28)
        edges = defaultdict(dict)
        for a, b, n in load(f"edges{week}").iter_rows():
            edges[a][b] = n
        week_q = queries.filter(
            pl.col("anchor").is_between(w * DAY, (w + 7) * DAY, closed="left")
        )
        for offset in range(7):
            day = w + offset
            lower = day - 1 if week or offset else 0
            known.update(
                views.filter(pl.col("d").is_between(lower, day, closed="left"))[
                    "itemid"
                ].to_list()
            )
            for _, item, prop, value in updates.filter(
                pl.col("d").is_between(lower, day, closed="left")
            ).iter_rows():
                (avail if prop == "available" else category)[item] = value
            if not offset:
                # The daily sensitivity experiment changes only the catalog.
                frozen_cat = category.copy()
                items = sorted(known)
                pl.DataFrame(
                    {
                        "itemid": items,
                        "available": [avail.get(i) for i in items],
                        "category": [category.get(i) for i in items],
                        "views7": [pop7.get(i, 0) for i in items],
                        "views28": [pop28.get(i, 0) for i in items],
                    }
                ).write_parquet(ROOT / f"catalog{week}.parquet")
                reach = defaultdict(set)
                catalogs = defaultdict(set)
                head = Counter()
                num = Counter()
                scored = []
            for policy in POLICIES if offset == 0 else ["daily"]:
                eligible = {i for i in known if allowed(policy, avail.get(i))}
                catalogs[policy].update(eligible)
                system = Baselines(eligible, frozen_cat, pop7, pop28, edges)
                top = set(system.order[: (len(eligible) + 99) // 100])
                block = (
                    week_q
                    if policy != "daily"
                    else week_q.filter(
                        pl.col("anchor").is_between(
                            day * DAY, (day + 1) * DAY, closed="left"
                        )
                    )
                )
                assert len(eligible) > 101
                for visitor, t, a, past, truth in block.iter_rows():
                    num[policy] += 1
                    if truth:
                        m = sum(i in eligible for i in truth)
                        upper = ideal(m) / ideal(len(truth))
                        if policy == "weekly":
                            statuses.update(
                                "unseen" if i not in known else avail.get(i, "unknown")
                                for i in truth
                            )
                    for model in MODELS:
                        key = (policy, model)
                        pred = system.recommend(model, a, 100 if truth else 10)
                        reach[key].update(pred[:10])
                        head[key] += len(top.intersection(pred[:10]))
                        if not truth:
                            continue
                        assert (
                            len(pred) == 100
                            and a not in pred
                            and eligible.issuperset(pred)
                        )
                        vals = metrics(pred, truth)
                        for i in truth:
                            reason = loss(i, pred, known, avail, eligible)
                            if model == "B2" and reason == "below100":
                                reason = (
                                    "edge_cut" if i in edges.get(a, {}) else "no_edge"
                                )
                            losses[key][reason] += 1
                        scored.append(
                            (
                                visitor,
                                t,
                                segment(past),
                                policy,
                                model,
                                week + 1,
                                upper,
                                m / len(truth),
                                *vals,
                            )
                        )
            if offset == 6:
                assert all(n == week_q.height for n in num.values())
                for (p, b), items in reach.items():
                    exposure.append(
                        {
                            "week": week + 1,
                            "policy": p,
                            "model": b,
                            "items": len(items),
                            "catalog": len(catalogs[p]),
                            "coverage": len(items) / len(catalogs[p]),
                            "head": head[p, b] / (num[p] * 10),
                            "requests": num[p],
                        }
                    )
                df = pl.DataFrame(
                    scored,
                    orient="row",
                    schema=[
                        "visitor",
                        "anchor",
                        "segment",
                        "policy",
                        "model",
                        "week",
                        "ceiling",
                        "reachable",
                        "ndcg",
                        "hr",
                        "recall",
                        "oracle",
                    ],
                )
                df.write_parquet(ROOT / f"scores{week}.parquet")
                print(week + 1, df.height, flush=True)
    total = sum(statuses.values())
    assert all(sum(x.values()) == total for x in losses.values())
    Path("reports/exposure.json").write_text(
        json.dumps(
            {
                "statuses": sorted(statuses.items()),
                "weekly": exposure,
                "loss": {
                    p + "_" + b: dict(sorted(c.items())) for (p, b), c in losses.items()
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    evaluate()
