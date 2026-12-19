import json
from pathlib import Path

import pytest
from chdb import session
from recsys.windows import DAY, GAP, boundaries


def test_split():
    assert boundaries(0, 130 * DAY + 5) == (60 * DAY, 102 * DAY, 130 * DAY)
    with pytest.raises(ValueError):
        boundaries(0, 90 * DAY)


@pytest.fixture(scope="module")
def db():
    engine = session.Session()
    for stmt in Path("sql/schema.sql").read_text().split(";"):
        if stmt.strip():
            engine.query(stmt)
    yield engine
    engine.close()


def query(db, events):
    db.query("TRUNCATE TABLE rr.events")
    values = ",".join(f"({t},1,'{kind}',{item},'')" for t, item, kind in events)
    db.query("INSERT INTO rr.events VALUES " + values)
    sql = Path("sql/sessions.sql").read_text() + " ORDER BY anchor"
    rows = str(db.query(sql, "JSONEachRow")).splitlines()
    return [
        (
            int(row["anchor"]),
            int(row["past"]),
            int(row["width"]),
            sorted(set(row["next_items"]) - {row["itemid"]}),
        )
        for row in map(json.loads, rows)
    ]


@pytest.mark.parametrize(
    "pairs,expected",
    [
        ([(0, 1)], [(0, 0, 1, [])]),
        ([(0, 1), (0, 1), (1, 1), (2, 2)], [(0, 0, 1, [2])]),
        ([(0, 1), (1, 2), (1, 3)], [(0, 0, 1, [2, 3])]),
        ([(0, 1), (0, 2)], [(0, 0, 2, [])]),
        ([(0, 1), (GAP, 2)], [(0, 0, 1, []), (GAP, 1, 1, [])]),
        ([(0, 1), (GAP - 1, 2)], [(0, 0, 1, [2])]),
        ([(0, 1), (1, 1), (GAP, 2)], [(0, 0, 1, [2])]),
        ([(0, 1), (2, 1), (GAP + 1, 2)], [(0, 0, 1, [])]),
        ([(DAY - 1, 1), (DAY, 2)], [(DAY - 1, 0, 1, [2])]),
        ([(5, 1), (1, 2), (3, 3)], [(1, 0, 1, [3])]),
    ],
)
def test_examples(db, pairs, expected):
    assert query(db, [(t, i, "view") for t, i in pairs]) == expected


def test_other_events(db):
    assert query(db, [(1, 1, "addtocart"), (2, 2, "view"), (5, 3, "transaction")]) == [
        (2, 0, 1, [])
    ]


def test_cart_window_and_first_view_are_shared_by_audit_and_replay(db):
    events = [
        (0, 8, "addtocart"),
        (1, 1, "view"),
        (1, 2, "addtocart"),
        (2, 1, "addtocart"),
        (2, 3, "addtocart"),
        (3, 3, "addtocart"),
        (3, 4, "view"),
        (3, 5, "view"),
        (GAP + 1, 6, "addtocart"),
        (GAP + 2, 7, "addtocart"),
        (2 * GAP + 2, 8, "addtocart"),
    ]
    assert query(db, events) == [(1, 0, 1, [4, 5])]
    sql = Path("sql/sessions.sql").read_text()
    row = json.loads(str(db.query(sql, "JSONEachRow")))
    assert sorted(row["cart"]) == [3, 6]
    assert query(db, [(1, 1, "view"), (GAP + 1, 2, "addtocart")]) == [(1, 0, 1, [])]
    assert json.loads(str(db.query(sql, "JSONEachRow")))["cart"] == []
