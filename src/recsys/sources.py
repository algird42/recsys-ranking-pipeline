"""Item neighbours, ALS fold-in and exact inner-product retrieval."""

import numpy as np
import polars as pl
from scipy import sparse


def interactions(ticks, cut, nitems):
    # Limit large visitor profiles before forming the sparse product.
    data = (
        ticks.filter(pl.col("ts") < cut)
        .group_by("visitorid", maintain_order=True)
        .agg(pl.col("itemid").tail(50))
        .filter(pl.col("itemid").list.n_unique() > 1)
    )
    users = np.repeat(np.arange(data.height), data["itemid"].list.len().to_numpy())
    items = data["itemid"].explode().to_numpy()
    return sparse.csr_matrix(
        (np.ones(len(items), dtype="float32"), (users, items)),
        shape=(data.height, nitems),
    )


def bm25(x, k=1.2, b=0.75):
    # Each item is a document, its visitors are terms. Robertson IDF with +1.
    docs = x.T.tocsr()
    lengths = np.asarray(docs.sum(axis=1)).ravel()
    norm = k * (1 - b + b * lengths / lengths[lengths > 0].mean())
    freq = np.diff(x.indptr)
    idf = np.log1p(((lengths > 0).sum() - freq + 0.5) / (freq + 0.5))
    docs.data[:] = (
        idf[docs.indices]
        * (k + 1)
        * docs.data
        / (docs.data + np.repeat(norm, np.diff(docs.indptr)))
    )
    return docs


def nearest(docs, anchors):
    unique = np.unique(anchors)
    transpose = docs.T.tocsr()
    result = {}
    for start in range(0, len(unique), 1024):
        batch = unique[start : start + 1024]
        block = docs[batch] @ transpose
        for j, i in enumerate(batch):
            lo, hi = block.indptr[j : j + 2]
            ids = block.indices[lo:hi]
            scores = block.data[lo:hi]
            result[int(i)] = ids[np.lexsort((ids, -scores))].tolist()
    return result


def fit_als(x, seed):
    from implicit.cpu.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(
        factors=32,
        iterations=8,
        regularization=0.1,
        alpha=10,
        num_threads=4,
        random_state=seed,
    )
    model.fit(x, show_progress=False)
    return model.item_factors


def fold_in(factors, history, current):
    # Recompute user vectors with binary confidence c=10 on the live prefix.
    gram = factors.T @ factors + 0.1 * np.eye(factors.shape[1], dtype=np.float32)
    result = np.zeros((len(history), factors.shape[1]), np.float32)
    for begin in range(0, len(history), 1024):
        h = history[begin : begin + 1024]
        ids = np.column_stack([h, current[begin : begin + len(h)]])
        duplicate = (np.tril(ids[:, :, None] == ids[:, None, :], -1)).any(axis=2)
        y = factors[ids] * (~duplicate & (ids >= 0))[:, :, None]
        valid = (y[:, :-1] != 0).any(axis=(1, 2))
        rhs = 10 * y.sum(axis=1)
        vectors = np.linalg.solve(
            gram + 9 * (y.transpose(0, 2, 1) @ y), rhs[:, :, None]
        )[:, :, 0]
        result[begin : begin + len(h)] = vectors * valid[:, None]
    return result


def search(vectors, items, queries, k=101):
    import faiss

    faiss.omp_set_num_threads(4)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors[items], dtype="float32"))
    rows = np.flatnonzero(np.any(queries, axis=1))
    result = [[] for _ in queries]
    for start in range(0, len(rows), 512):
        chunk = rows[start : start + 512]
        similarity, pos = index.search(
            np.ascontiguousarray(queries[chunk], dtype="float32"), min(k, len(items))
        )
        for r, s, idx in zip(chunk, similarity, pos, strict=True):
            candidates = items[idx]
            result[r] = candidates[np.lexsort((candidates, -s))].tolist()
    return result


def fuse(sources, rrf=60, limit=100):
    scores = {}
    for source in sources:
        for rank, i in enumerate(source, 1):
            scores[i] = scores.get(i, 0) + 1 / (rrf + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]
