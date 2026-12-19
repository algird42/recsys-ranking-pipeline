import numpy as np


def feature_matrix(ids, current, h, past, raw, c, p1, p7, p28):
    cc = c[ids]
    same = (cc == c[current, None]) & (cc != 0)
    seen = np.zeros_like(ids)
    freq = np.zeros_like(ids)
    for j in reversed(range(h.shape[1])):
        seen[ids == h[:, j, None]] = j + 1
        freq += (cc == c[h[:, j, None]]) & (cc != 0)
    ranks = raw[:, :5]
    features = {
        "H_rank": np.broadcast_to(np.arange(1, 101), ids.shape),
        "votes": (ranks > 0).sum(1),
        "rrf": np.where(ranks > 0, 1 / (60 + ranks), 0).sum(1),
    }
    for j, name in enumerate(["B1", "B2", "KNN", "ALS", "TT"]):
        features[name + "_inv"] = 1 / np.where(ranks[:, j] > 0, ranks[:, j], np.inf)
        features[name + "_missing"] = ranks[:, j] == 0
    features.update(
        transitions=np.log1p(raw[:, 5]),
        in_stock=raw[:, 6],
        als_score=raw[:, 7],
        tt_score=raw[:, 8],
        views1=np.log1p(p1[ids]),
        views7=np.log1p(p7[ids]),
        views28=np.log1p(p28[ids]),
        trend=(1 + p7[ids]) / (1 + p28[ids]),
        same_cat=same,
        known_cat=cc > 0,
        cat_freq=freq,
        repeat=seen > 0,
        recency=1 / (1 + seen),
        past=np.broadcast_to(np.log1p(past)[:, None], ids.shape),
    )
    return features


def fuse(sources, rrf=60, limit=100):
    scores = {}
    for source in sources:
        for rank, i in enumerate(source, 1):
            scores[i] = scores.get(i, 0) + 1 / (rrf + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]
