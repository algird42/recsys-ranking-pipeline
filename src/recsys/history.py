"""Chronological development interactions and supervised tower examples."""

import numpy as np

from recsys.slices import CUT, ROOT


def export():
    from chdb import session

    db = session.Session("data/chdb")
    db.query("SET max_threads=4")
    if not (int(str(db.query("SELECT max(ts) FROM rr.events", "TSV"))) < CUT):
        raise ValueError("Development events overlap the holdout")
    for name, q in [
        (
            "ticks",
            """SELECT DISTINCT ts,visitorid,itemid FROM rr.events
            WHERE event='view' ORDER BY visitorid,ts,itemid""",
        ),
        (
            "examples",
            """SELECT visitorid,anchor,itemid,dst FROM rr.sessions ARRAY JOIN next_items AS dst
                WHERE width=1 AND dst!=itemid ORDER BY visitorid,anchor,dst""",
        ),
    ]:
        db.query(
            q
            + f" INTO OUTFILE '{(ROOT / name).resolve()}.parquet' TRUNCATE FORMAT Parquet"
        )
    db.close()


def histories(ticks, queries, k=12):
    # Stable item order within simultaneous past ticks. Exclude the full anchor tick.
    t = ticks["ts"].to_numpy()
    v = ticks["visitorid"].to_numpy().astype("int64")
    items = ticks["itemid"].to_numpy().astype("int64")
    visitors = queries["visitorid"].to_numpy().astype("int64")
    stride = 1 << 35
    origin = t.min()
    if not (t.max() - origin < stride and v.max() < 1 << 28):
        raise ValueError("Visitor or timestamp outside history key range")
    keys = v * stride + (t - origin)
    if not ((np.diff(keys) >= 0).all()):
        raise ValueError("Unsorted visitor history")
    at = np.searchsorted(
        keys, visitors * stride + (queries["anchor"].to_numpy() - origin)
    )
    idx = at[:, None] - np.arange(1, k + 1)
    return np.where(
        (idx >= 0) & (v[idx.clip(min=0)] == visitors[:, None]),
        items[idx.clip(min=0)],
        -1,
    )


if __name__ == "__main__":
    export()
