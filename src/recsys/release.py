"""Publish an immutable serving directory. No executable model pickles in the API."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

FILES = ["bundle.npz", "L.txt", "X.txt"]
SCHEMA = 1
FEATURES = [
    "H_rank",
    "votes",
    "rrf",
    "B1_inv",
    "B1_missing",
    "B2_inv",
    "B2_missing",
    "KNN_inv",
    "KNN_missing",
    "ALS_inv",
    "ALS_missing",
    "TT_inv",
    "TT_missing",
    "transitions",
    "in_stock",
    "als_score",
    "tt_score",
    "views1",
    "views7",
    "views28",
    "trend",
    "same_cat",
    "known_cat",
    "cat_freq",
    "repeat",
    "recency",
    "past",
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identifier(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[
        :16
    ]


def verify(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        meta["schema"] != SCHEMA
        or meta["features"] != FEATURES
        or folder.name != identifier(meta)
        or set(meta["files"]) != set(FILES)
        or any(digest(folder / f) != meta["files"][f] for f in FILES)
    ):
        raise ValueError("Incompatible release or checksum mismatch")
    return meta


def publish(root, arrays, models, day, demo):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        np.savez_compressed(folder / "bundle.npz", **arrays)
        for k, m in models.items():
            m.save_model(str(folder / f"{k}.txt"))
        meta = dict(
            schema=SCHEMA,
            features=FEATURES,
            snapshot_ms=int(day),
            demo=demo,
            files={f: digest(folder / f) for f in FILES},
        )
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
        dest = root / identifier(meta)
        if not dest.exists():
            folder.rename(dest)
        verify(dest)
    return dest


def real():
    import joblib
    import polars as pl
    from recsys.baseline import load
    from recsys.sources import bm25, interactions, nearest

    from recsys.ltr import DAY, OUT, START
    from recsys.ltr_features import dense
    from recsys.retrieve import prepare

    capture = []
    q, cat, cats, _, als, _, tt, _, _ = prepare(5, 42, capture)
    day = START // DAY + 35
    if json.loads((OUT / "week5.json").read_text())["features"] != FEATURES:
        raise ValueError("Unexpected release feature schema")
    ticks = load("ticks")
    flags = dict(cat.select("itemid", "available").iter_rows())
    pool = np.array(sorted(i for i, v in flags.items() if v != "0"), np.int32)
    docs = bm25(interactions(ticks, day * DAY, len(als)))
    gate = set(pool.tolist())
    offsets = [0]
    neighbours = []
    known = np.sort(cat["itemid"].to_numpy())
    for batch in np.array_split(known, 12):
        result = nearest(docs, batch)
        for a in batch:
            neighbours.extend([i for i in result[a] if i in gate and i != a][:100])
            offsets.append(len(neighbours))
    profile = (
        ticks.filter(pl.col("ts") < day * DAY)
        .group_by("visitorid", maintain_order=True)
        .agg(pl.len().alias("past"), pl.col("itemid").tail(12).reverse().alias("items"))
    )
    profiles = np.full((profile.height, 12), -1, dtype="int32")
    for j, row in enumerate(profile["items"].to_list()):
        profiles[j, : len(row)] = row
    arrays = dict(
        pool=pool,
        known=known,
        neighbours=np.array(neighbours, np.int32),
        offsets=offsets,
        flags=dense((i, 1) for i in pool if flags[i] == "1"),
        edges=load("edges5").to_numpy().astype("int32"),
        cat=dense((i, int(v) + 1) for i, v in cats.items()),
        p1=dense(
            load("views")
            .filter(pl.col("d") == day - 1)
            .select("itemid", "n")
            .iter_rows()
        ),
        p7=dense(cat.select("itemid", "views7").iter_rows()),
        p28=dense(cat.select("itemid", "views28").iter_rows()),
        visitors=profile["visitorid"].to_numpy(),
        past=profile["past"].to_numpy(),
        history=profiles,
        als=als,
        tt=tt,
        **{k: v.numpy() for k, v in capture[0].state_dict().items() if k != "cat"},
    )
    models = {k: joblib.load(OUT / f"{k}.local.joblib") for k in ["L", "X"]}
    dest = publish(Path("artifacts/releases"), arrays, models, day * DAY, False)
    print(dest, flush=True)
    # Archived outcomes are used only for offline parity and delayed diagnostics.
    batch = q.filter(pl.col("anchor") < (day + 1) * DAY)
    live = ticks.filter((pl.col("ts") >= day * DAY) & (pl.col("ts") < (day + 1) * DAY))
    from collections import defaultdict

    prefix = defaultdict(list)
    for ts, v, i in live.iter_rows():
        prefix[v].append((ts, i))
    examples = []
    for r, (v, t, i, past, truth) in enumerate(batch.iter_rows()):
        events = [dict(timestamp=ts, itemid=b) for ts, b in prefix[v] if ts < t]
        examples.append(
            dict(
                row=r,
                past=past,
                truth=truth,
                request=dict(
                    visitorid=v,
                    itemid=i,
                    timestamp=t,
                    history=events[-12:],
                    history_count=len(events),
                    k=10,
                ),
            )
        )
    (dest.parent.parent / "requests.json").write_text(json.dumps(examples))
    (dest.parent.parent / "current").write_text(dest.name)


if __name__ == "__main__":
    real()
