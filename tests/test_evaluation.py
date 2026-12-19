from math import log2

import pytest

from recsys.evaluation import Baselines, allowed, loss, metrics


def test_relevance():
    assert metrics([], [1]) == (0, 0, 0, 0)
    assert metrics([1, 2], [2]) == pytest.approx((1 / log2(3), 1, 1, 1))
    assert metrics([1], [1, 2]) == pytest.approx(
        (1 / (1 + 1 / log2(3)), 1, 0.5, 1 / (1 + 1 / log2(3)))
    )
    assert metrics(list(range(101)), [10, 99, 100])[:3] == (0, 0, 2 / 3)
    with pytest.raises(ValueError):
        metrics([1, 1], [1])


def test_availability():
    flags = ["0", "1", None]
    for policy, mask in [
        ("weekly", [False, True, True]),
        ("strict", [False, True, False]),
        ("all", [True] * 3),
    ]:
        assert [allowed(policy, x) for x in flags] == mask
    assert [
        loss(i, list(range(100)), set(range(103)), {101: "0"}, set(range(101)))
        for i in [9, 10, 100, 101, 102, 103]
    ] == ["hit", "rank11_100", "below100", "off", "unknown", "unseen"]


def test_direction_and_backfill():
    b = Baselines(
        {1, 2, 3, 4},
        {1: "a", 3: "a"},
        {1: 8, 2: 6, 3: 1},
        {4: 1},
        {1: {4: 3, 2: 1, 5: 7}},
    )
    assert b.recommend("B0", 1) == [2, 3, 4]
    assert b.recommend("B1", 1) == [3, 2, 4]
    assert b.recommend("B2", 1) == [4, 2, 3]
    assert b.recommend("B2", 4) == [1, 2, 3]
    assert b.recommend("B1", 8, 2) == [1, 2]
    for m in ["B0", "B1", "B2"]:
        for a in range(6):
            assert b.recommend(m, a, 2) == b.recommend(m, a)[:2]


def test_paired_visitor_bootstrap():
    import polars as pl

    from recsys.compare import interval

    data = pl.DataFrame({"visitor": [1, 1, 2], "diff": [1.0, 1.0, -1.0]})
    assert interval(data, ["diff"], 100)["diff"] == pytest.approx([1 / 3, -1, 1])


def test_smoothing_ties_and_top_100():
    eligible = set(range(250))
    b = Baselines(
        eligible,
        {i: 1 for i in eligible},
        {9: 20, 3: 20},
        {9: 50},
        {9: {230: 2, 231: 2, 249: 5}},
    )
    assert b.recommend("B2", 9)[:4] == [249, 230, 231, 3]
    for m in ["B0", "B1", "B2"]:
        pred = b.recommend(m, 9)
        assert len(set(pred)) == 100 and 9 not in pred
        assert pred[:10] == b.recommend(m, 9, 10)
