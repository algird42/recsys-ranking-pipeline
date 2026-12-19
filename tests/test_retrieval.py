import numpy as np
import polars as pl
import torch

from recsys.history import histories
from recsys.sources import bm25, fold_in, fuse, interactions, nearest, search
from recsys.towers import contrastive


def test_history_is_strict_and_isolated():
    ticks = pl.DataFrame(
        {"visitorid": [1, 1, 2, 2, 2], "ts": [1, 4, 3, 7, 9], "itemid": [1, 2, 3, 4, 5]}
    )
    q = pl.DataFrame({"visitorid": [2, 2, 1, 3], "anchor": [7, 10, 1, 12]})
    assert histories(ticks, q, 2).tolist() == [[3, -1], [5, 4], [-1, -1], [-1, -1]]
    assert histories(ticks.head(3), q.head(1), 2).tolist() == [[3, -1]]
    assert interactions(ticks, 7, 6).shape == (1, 6)


def test_cooccurrence():
    ticks = pl.DataFrame(
        {
            "visitorid": [1, 1, 2, 2, 3, 3],
            "ts": [1, 2, 1, 2, 1, 2],
            "itemid": [1, 2, 1, 2, 3, 4],
        }
    )
    weights = bm25(interactions(ticks, 3, 6))
    result = nearest(weights, np.array([1, 5]))
    assert set(result[1]) == {1, 2} and result[5] == []


def test_als_requires_supported_history():
    factors = np.eye(3, dtype=np.float32)
    result = fold_in(
        factors, np.array([[-1, -1], [0, 0], [0, -1]]), np.array([1, 1, 1])
    )
    assert not result[0].any()
    assert np.allclose(result[1], result[2])
    assert np.isclose(result[1, 0], 10 / 10.1)
    assert search(factors, np.arange(3), result, 2) == [[], [0, 1], [0, 1]]


def test_mask_repeated_target_and_group():
    q = torch.eye(2)
    for targets, groups in [([1, 1], [1, 2]), ([1, 2], [5, 5])]:
        assert (
            contrastive(q, q, torch.tensor(targets), torch.tensor(groups)).item() == 0
        )


def test_rrf():
    assert fuse([[1, 2], [3, 2], []]) == [2, 1, 3]
    assert fuse([[], [5, 4]], limit=1) == [5]
