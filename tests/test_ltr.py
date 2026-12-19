import numpy as np
import pytest

from recsys.ltr import GAP, MODELS, eligible, fit, predict, quality, ranking
from recsys.ltr_features import feature_matrix


def test_group_purge_and_no_positive():
    y = np.array([[0, 1], [0, 1], [0, 0], [1, 1]])
    assert eligible(y, np.array([4, 5, 4, 4]), GAP + 5).tolist() == [
        True,
        False,
        False,
        False,
    ]


def test_ties_and_unreachable_targets():
    ids = np.array([[7, 3, 6], [1, 3, 6]])
    order = ranking(np.ones((2, 3)), ids)
    assert order.tolist() == [[1, 2, 0], [0, 1, 2]]
    y = np.zeros((2, 100), dtype="uint8")
    y[0, 0] = 1
    ndcg, hr = quality(np.tile(np.arange(100), (2, 1)), y, np.array([2, 1]))
    assert ndcg == pytest.approx([1 / (1 + 1 / np.log2(3)), 0])
    assert hr.tolist() == [True, False]


def test_schema_and_unknown_history():
    ids = np.arange(100)[None, :]
    raw = np.zeros((1, 9, 100))
    raw[0, 1, 1] = 1
    lookup = np.zeros(103)
    f = feature_matrix(
        ids,
        np.array([101]),
        np.array([[2, -1]]),
        np.array([1]),
        raw,
        lookup,
        lookup,
        lookup,
        lookup,
    )
    assert len(f) == 27 and f["B2_inv"][0, 1] == 1 and f["B2_missing"][0, 0]
    assert not f["same_cat"].any() and not f["cat_freq"].any()
    assert f["repeat"].sum() == 1 and f["repeat"][0, 2]


@pytest.mark.parametrize("key", MODELS)
def test_fit_one_query_group_per_hundred(key):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1200, 5)).astype("float32")
    y = np.zeros((12, 100), dtype="uint8")
    y[:, 2] = 1
    model = fit(key, x, y, 16)
    pred = predict(model, key, x)
    assert pred.shape == (1200,) and np.isfinite(pred).all()
    if key != "P0":
        assert np.allclose(
            pred, predict(model, key, x, 0, 8) + predict(model, key, x, 8, 8)
        )


def test_real_metric_matches_reference_at_ties():
    from recsys.evaluation import metrics

    rng = np.random.default_rng(42)
    ids = np.arange(100)[None, :]
    labels = np.zeros_like(ids)
    labels[0, [0, 20]] = 1
    order = ranking(rng.integers(0, 3, size=ids.shape), ids)
    dcg, hit = quality(order, labels, np.array([3]))
    expected = metrics(order[0].tolist(), [0, 20, 999])
    assert dcg[0] == pytest.approx(expected[0])
    assert hit[0] == expected[1]


def test_no_history_condition_disables_personal_votes():
    from recsys.ltr_ablation import Reduced

    batch = Reduced(-1)
    sources = {"B1": [1], "B2": [2], "KNN": [3], "ALS": [4], "TT": []}
    vectors = np.ones((110, 2), dtype=np.float32)
    user = np.ones(2, dtype=np.float32)
    batch.add(
        0,
        list(range(1, 101)),
        sources,
        {},
        {},
        vectors,
        user,
        vectors,
        user,
        list(range(5, 105)),
    )
    assert 4 not in batch.context.ids[0] and 4 in batch.no_tt.ids[0]
    assert not batch.context.rows[0][3].any()
    assert not batch.context.rows[0][7].any()
