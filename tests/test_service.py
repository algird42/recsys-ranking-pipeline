import json
import shutil

import pytest
from fastapi.testclient import TestClient
from recsys.demo import build

from recsys.api import create
from recsys.engine import Engine
from recsys.release import identifier, verify


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return build(tmp_path_factory.mktemp("serving"))


@pytest.fixture
def service(folder):
    e = Engine(folder)
    with TestClient(create(e)) as client:
        yield client, e


Q = dict(itemid=1, visitorid=7, timestamp=100)


def rec(client, q):
    return client.post("/v1/recommend", json=q)


def test_fallback_recovery(service):
    client, e = service
    assert client.get("/ready").json()["demo"]
    previous = rec(client, Q).json()
    for fault, i, route in [
        ("ranker", 1, "H"),
        ("index", 1, "B2"),
        ("index", 3, "B0"),
        (None, 1, "ranked"),
    ]:
        e.fault = fault
        data = rec(client, {**Q, "itemid": i}).json()
        assert data["mode"] == route
        ids = [item["itemid"] for item in data["items"]]
        assert len(set(ids)) == 10 and i not in ids and set(ids) <= e.pool
    assert previous == data
    assert "index_unavailable" in client.get("/metrics").text
    e.pool.clear()
    assert client.get("/ready").status_code == 503 and rec(client, Q).status_code == 503


@pytest.mark.parametrize("key", ["L", "X"])
def test_contract(folder, key):
    e = Engine(folder, key)
    with TestClient(create(e)) as c:
        for v in [7, 234, None]:
            q = {**Q, "history": [dict(timestamp=80, itemid=2)], "k": 4}
            if v is None:
                q.pop("visitorid")
            else:
                q["visitorid"] = v
            data = rec(c, q).json()
            assert data == e.recommend(1, v, [2], 4)
            assert data["als_active"] == (v == 7)
        assert rec(c, dict(itemid=999999, timestamp=0)).json()["mode"] == "B0"


@pytest.mark.parametrize(
    "patch",
    [
        {"k": 0},
        {"k": 11},
        {"k": True},
        {"itemid": -1},
        {"timestamp": 86400000},
        {"history": [dict(timestamp=100, itemid=1)]},
        {"fault": "index"},
    ],
)
def test_bad_request(service, patch):
    assert rec(service[0], {**Q, **patch}).status_code == 422


def test_invalid_release(folder, tmp_path):
    clone = shutil.copytree(folder, tmp_path / folder.name)
    (clone / "L.txt").write_text("broken")
    with pytest.raises(ValueError):
        verify(clone)
    meta = json.loads((folder / "manifest.json").read_text())
    meta["features"].reverse()
    other = shutil.copytree(folder, tmp_path / identifier(meta))
    (other / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        Engine(other)


@pytest.mark.parametrize("n", [100, 101, 239, 1000, 1001])
@pytest.mark.parametrize("visitor", [7, None])
def test_full_and_compact_history_match_batch(service, monkeypatch, n, visitor):
    import numpy as np

    from recsys.release import FEATURES

    client, engine = service
    matrices = []
    original = engine.model.predict

    def capture(x, **kw):
        matrices.append(x.copy())
        return original(x, **kw)

    monkeypatch.setattr(engine.model, "predict", capture)
    # Pairs at equal times are ordered by item descending, as in the batch prefix.
    events = [dict(timestamp=i // 2, itemid=2 + i % 2) for i in range(n)]
    expected = engine.recommend(1, visitor, [e["itemid"] for e in reversed(events)], 10)
    payload = dict(itemid=1, visitorid=visitor, timestamp=n, history=events)
    response = rec(client, payload)
    if n <= 1000:
        assert response.json() == expected
    else:
        assert response.status_code == 422
    compact = {
        **payload,
        "history": list(reversed(events[-12:])) + [events[-1]],
        "history_count": n,
    }
    assert rec(client, compact).json() == expected
    assert len(matrices) >= 2
    for m in matrices:
        np.testing.assert_array_equal(m, matrices[0])
        np.testing.assert_allclose(
            m[:, FEATURES.index("past")], np.log1p(n + (2 if visitor else 0))
        )


@pytest.mark.parametrize("count", [-1, 0, 2, True, 2**31])
def test_inconsistent_history_count(service, count):
    event = dict(timestamp=1, itemid=2)
    assert (
        rec(
            service[0], {**Q, "history": [event, event], "history_count": count}
        ).status_code
        == 422
    )
