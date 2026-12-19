"""Rebuild retrieval and refit the ranker without the tower or any personal signals."""

import json
import sys

import numpy as np
from recsys.sources import fuse

from recsys.ltr import (
    DAY,
    OUT,
    ROOT,
    START,
    eligible,
    fit,
    predict,
    quality,
    ranking,
    read,
)
from recsys.ltr_features import Collector
from recsys.retrieve import evaluate


class Reduced:
    reduced = True

    def __init__(self, w):
        self.no_tt = Collector(w, "noTT")
        self.context = Collector(w, "context")

    def add(self, r, ids, sources, counts, flags, als, u, tt, user, base):
        assert not sources["TT"]
        self.no_tt.add(r, ids, sources, counts, flags, als, u, tt, user)
        local = {**sources, "ALS": []}
        candidates = list(dict.fromkeys(fuse(local.values()) + base))[:100]
        self.context.add(
            r, candidates, local, counts, flags, als, np.zeros_like(u), tt, user
        )

    def save(self, *args):
        self.no_tt.save(*args)
        self.context.save(*args)


def inputs(w, v):
    x, y, ids = [
        np.load(ROOT / f"{v}{k}{w}.npy", mmap_mode="r") for k in ["x", "y", "ids"]
    ]
    return x, y, ids, read(w)[-1]


def ablate(f, v):
    start = 2 * f
    chunks = []
    for w in range(start - 4, start):
        x, y, _, g = inputs(w, v)
        mask = eligible(y, g["anchor"].to_numpy(), START + start * 7 * DAY)
        chunks.append((x[mask], y[mask]))
    x, y = [np.concatenate(a) for a in zip(*chunks, strict=True)]
    del chunks
    rounds = json.loads((OUT / f"L-fold{f}.json").read_text())["rounds"]
    model = fit("L", x.reshape(-1, x.shape[-1]), y, rounds)
    del x, y
    for w in [start, start + 1]:
        x, y, ids, g = inputs(w, v)
        pred = predict(model, "L", x.reshape(-1, x.shape[-1])).reshape(y.shape)
        order = ranking(pred, ids)
        nt = g["ntruth"].to_numpy()
        np.savez(
            OUT / f"{v}{w}.npz", ndcg=quality(order, y, nt)[0], recall=y.sum(1) / nt
        )
    print(f, v, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        w = int(sys.argv[2])
        evaluate(w, collector=Reduced(w))
    else:
        ablate(int(sys.argv[1]), sys.argv[2])
