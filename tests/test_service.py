import json
import shutil

import pytest
from fastapi.testclient import TestClient

from recsys.api import create
from recsys.demo import build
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
