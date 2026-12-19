"""Replay a completed UTC day. Release input never contains target labels."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from recsys.evaluation import metrics

from recsys.api import create
from recsys.engine import Engine, locate
from recsys.ltr import OUT, ranking, read


def audit(key, fixture, folder):
    engine = Engine(folder, key)
    x, _, ids, _ = read(5)
    from recsys.release import FEATURES

    offline_als = (
        x.reshape(len(ids), 100, -1)[:, :, FEATURES.index("ALS_inv")] > 0
    ).any(axis=1)
    parity = Counter()
    score = np.load(OUT / f"{key}5.npy")
    expected = np.take_along_axis(ids, ranking(score, ids)[:, :10], axis=1)
    modes = Counter()
    profiles = Counter()
    identical = Counter()
    delayed = []
    shown = set()
    faults = []
    with TestClient(create(engine)) as client:
        for record in fixture:
            req = record["request"]
            response = client.post("/v1/recommend", json=req)
            response.raise_for_status()
            obj = response.json()
            if not (obj["model"] == key and obj["release"] == folder.name):
                raise ValueError("Unexpected ranker or release")
            mode = obj["mode"]
            modes[mode] += 1
            items = [i["itemid"] for i in obj["items"]]
            shown.update(items)
            if not (
                len(set(items)) == 10
                and req["itemid"] not in items
                and (set(items) <= engine.pool)
            ):
                raise ValueError("Duplicate, current or unavailable recommendation")
            profile = (
                "known"
                if locate(engine.data["visitors"], req["visitorid"]) is not None
                else "new"
            )
            cohort = profile + "_" + mode
            profiles[cohort] += 1
            identical[cohort] += int(np.array_equal(items, expected[record["row"]]))
            if profile == "new":
                if not (not obj["als_active"]):
                    raise ValueError("ALS used without profile")
                if req["history"]:
                    anonymous = {k: v for k, v in req.items() if k != "visitorid"}
                    if not (client.post("/v1/recommend", json=anonymous).json() == obj):
                        raise ValueError("Anonymous and unknown routes differ")
                    parity["anonymous_checked"] += 1
            same_policy = mode == "ranked" and obj["als_active"] == bool(
                offline_als[record["row"]]
            )
            group = "aligned" if same_policy else "different_policy"
            parity[group] += 1
            parity[group + "_exact"] += int(
                np.array_equal(items, expected[record["row"]])
            )
            delayed.append(metrics(items, record["truth"])[:2])
        for failure in [None, "ranker", "index", None]:
            engine.fault = failure
            for source, anchor in [
                (
                    "transition",
                    next(
                        i
                        for i, edges in engine.edges.items()
                        if i in engine.cats and engine.pool.intersection(edges)
                    ),
                ),
                ("popular", next(i for i in engine.pool if i not in engine.edges)),
            ]:
                obj = client.post(
                    "/v1/recommend", json=dict(timestamp=engine.day, itemid=anchor)
                ).json()
                want = {
                    "ranker": "H",
                    "index": "B2" if source == "transition" else "B0",
                    None: "ranked",
                }[failure]
                if not (obj["mode"] == want):
                    raise ValueError("Fallback route mismatch")
                faults.append([failure, source, want])
        if not (client.get("/metrics").status_code == 200):
            raise ValueError("Metrics endpoint unavailable")
    return dict(
        release=folder.name,
        requests=len(fixture),
        modes=modes,
        profiles=profiles,
        exact=identical,
        parity=parity,
        faults=faults,
        ndcg10=float(np.mean(delayed, axis=0)[0]),
        hr10=float(np.mean(delayed, axis=0)[1]),
        coverage=len(shown) / len(engine.pool),
    )


def main():
    folder = Path("artifacts/releases") / Path("artifacts/current").read_text().strip()
    fixture = json.loads(Path("artifacts/requests.json").read_text())
    out = {key: audit(key, fixture, folder) for key in ["L", "X"]}
    Path("reports/serving_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
