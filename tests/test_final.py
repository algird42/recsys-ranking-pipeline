import numpy as np
import pytest
from recsys.final_report import gates, metrics, paired
from recsys.evaluation import metrics as reference


def test_cluster_draws_keep_repeat_visitors_and_query_denominator():
    values = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    rng = np.random.default_rng(42)
    rows = [[0], [1, 2, 3]]
    draws = [
        values[rows[i] + rows[j]].mean(0) for i, j in rng.integers(2, size=(51, 2))
    ]
    np.testing.assert_allclose(
        paired([11, 12, 12, 12], values, 51),
        np.quantile(draws, [0.025, 0.975], axis=0).T,
    )


@pytest.mark.parametrize("targets", [[101], [1, 101], [2, 4, 9, 10, 11, 100, 101]])
def test_ideal_includes_missed_and_unavailable_targets(targets):
    assert metrics([i if i <= 100 else 0 for i in targets]) == pytest.approx(
        reference(list(range(1, 101)), targets)
    )


def test_release_is_conjunctive_and_gain_is_strict():
    assert all(gates(0.002001, 0.9, 100, 0).values())
    for case in [
        (0.002, 1, 1, 0),
        (0.1, 0.899, 1, 0),
        (0.1, 1, 100.01, 0),
        (0.1, 1, 1, 1),
    ]:
        assert not all(gates(*case).values())


def test_published_decision_and_cohorts():
    import json
    from recsys.final_report import REPORT, LOCK, digest

    data = json.loads(REPORT.read_text())
    assert data["lock"] == digest(LOCK)
    assert len(data["seals"]) == len(data["weeks"]) == 4
    assert sum(w["all"] for w in data["weeks"]) == data["all"]
    assert sum(w["n"] for w in data["weeks"]) == data["whole"]["n"]
    assert (
        sum(data["segments"][k]["n"] for k in ("0", "1–5", "6–20", "21+"))
        == data["whole"]["n"]
    )
    assert data["checks"] == gates(
        data["whole"]["ci"]["gain"][0],
        data["ratio"],
        data["latency"],
        data["violations"],
    )
    assert all(data["checks"].values()) == data["admit"]
