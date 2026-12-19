"""One-way, outcome-blind walk forward. Only sealed predictions enter the report."""

from collections import defaultdict
from pathlib import Path
import hashlib, json, subprocess, sys, tomllib
import numpy as np
import polars as pl
from recsys.slices import CUT, DAY, GAP, ROOT, START
from recsys.ltr import OUT, fit, eligible, predict, ranking
from recsys.ltr_features import Collector, dense
from recsys.history import histories
from recsys.retrieve import prepare
from recsys.sources import search
from recsys.evaluation import Baselines
from recsys.online_features import feature_matrix, fuse
from recsys.release import digest, FEATURES
from recsys.windows import utc

D = Path("artifacts/final")
LOCK = Path("reports/final_lock.json")
CFG = Path("configs/final.toml")
P = tomllib.loads(CFG.read_text())
END = CUT + 28 * DAY
assert utc(CUT) == P["start"] and utc(END) == P["end_exclusive"]


def inputs():
    files = [
        CFG,
        Path("uv.lock"),
        Path("reports/http_load.json"),
        Path("reports/audit.json"),
        *Path("sql").glob("*.sql"),
        *Path("data/raw").glob("*.csv"),
        *[f for f in Path("src/recsys").glob("*.py") if f.name != "final_report.py"],
    ]
    for w in range(2, 6):
        files.extend(
            [
                ROOT / f"groups{w}.parquet",
                OUT / f"x{w}.npy",
                OUT / f"y{w}.npy",
                OUT / f"week{w}.json",
            ]
        )
    return {str(f): digest(f) for f in sorted(files)}


def write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, sort_keys=True)
        out.write("\n")


def lock():
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("commit code first")
    write(
        LOCK,
        dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            inputs=inputs(),
            weeks=[utc(CUT + i * 7 * DAY) for i in range(5)],
        ),
    )


def read(name):
    return pl.read_parquet(D / f"{name}.parquet")


def export():
    from chdb import session

    db = session.Session(str((D / "warehouse").resolve()))

    def run(q):
        return db.query(q)

    def save(name, q):
        run(q + f" INTO OUTFILE '{(D / name).resolve()}.parquet' FORMAT Parquet")

    for s in [
        "max_threads=4",
        "max_memory_usage=3221225472",
        "max_bytes_before_external_sort=400000000",
        "max_bytes_before_external_group_by=400000000",
    ]:
        run("SET " + s)
    for stmt in Path("sql/schema.sql").read_text().split(";"):
        if stmt.strip():
            run(stmt)
    raw = Path("data/raw").resolve()
    run(f"""INSERT INTO rr.events SELECT * FROM file('{raw}/events.csv',CSVWithNames,
    'timestamp Int64, visitorid UInt32, event String, itemid UInt32, transactionid String') WHERE timestamp < {END}""")
    run(f"""INSERT INTO rr.properties SELECT * FROM file('{raw}/item_properties_part*.csv', CSVWithNames,
    'timestamp Int64, itemid UInt32, property String, value String') WHERE property IN ('available','categoryid') AND timestamp < {END}""")
    sql = (
        Path("sql/sessions.sql")
        .read_text()
        .replace(
            "AS views", "AS views, groupUniqArrayIf(itemid,event='addtocart') AS carts"
        )
    )
    sql = (
        sql.replace("argMin(views,ts)", "argMinIf(views,ts,notEmpty(views))")
        .replace("min(ts) AS anchor", "minIf(ts,notEmpty(views)) AS anchor")
        .replace("argMin(history,ts)", "argMinIf(history,ts,notEmpty(views))")
    )
    sql = sql.replace("groupArray((ts,views))", "groupArray((ts,views,carts))").replace(
        "WHERE notEmpty(views) GROUP BY visitorid,sid",
        "GROUP BY visitorid,sid HAVING countIf(notEmpty(views))>0",
    )
    sql = sql.replace(
        " AS next_items",
        """ AS next_items,
    arrayDistinct(arrayFilter(i -> i!=first_items[1],arrayFlatten(arrayMap(x -> x.3,arrayFilter(x -> x.1>anchor AND x.1<=anchor+1800000,timeline))))) AS cart""",
    )
    run(
        "CREATE TABLE rr.sessions ENGINE=MergeTree ORDER BY (anchor,visitorid,sid) AS "
        + sql
    )
    save(
        "queries",
        f"""SELECT visitorid,anchor,itemid,past,arraySort(arrayFilter(i -> i!=itemid,next_items)) AS truth
    FROM rr.sessions WHERE width=1 AND anchor>={CUT} AND anchor<{END - GAP} ORDER BY anchor,visitorid""",
    )
    save(
        "cart",
        f"SELECT visitorid,anchor,cart FROM rr.sessions WHERE width=1 AND anchor>={CUT} AND anchor<{END - GAP} ORDER BY anchor,visitorid",
    )
    save(
        "funnel",
        f"SELECT count() AS total,countIf(width!=1) AS ambiguous FROM rr.sessions WHERE anchor>={CUT} AND anchor<{END - GAP}",
    )
    save(
        "ticks",
        "SELECT DISTINCT ts,visitorid,itemid FROM rr.events WHERE event='view' ORDER BY visitorid,ts,itemid",
    )
    save(
        "examples",
        "SELECT visitorid,anchor,itemid,dst FROM rr.sessions ARRAY JOIN next_items AS dst WHERE width=1 AND dst!=itemid ORDER BY visitorid,anchor,dst",
    )
    save(
        "updates",
        f"""SELECT intDiv(ts,{DAY}) AS d,itemid,property,argMax(value,tuple(ts,value)) AS v
    FROM rr.properties GROUP BY d,itemid,property ORDER BY d,itemid,property""",
    )
    db.close()
    ticks = read("ticks")
    views = (
        ticks.with_columns(d=pl.col("ts") // DAY)
        .group_by("d", "itemid")
        .len("n")
        .sort("d", "itemid")
    )
    views.write_parquet(D / "views.parquet")
    for w in range(6, 10):
        day = START // DAY + w * 7
        v = views.filter(pl.col("d") < day)
        v.group_by("itemid").agg(
            *[
                pl.col("n").filter(pl.col("d") >= day - t).sum().alias(f"views{t}")
                for t in (7, 28)
            ]
        ).sort("itemid").write_parquet(D / f"catalog{w}.parquet")


def train(w, start):
    xs = []
    ys = []
    for i in range(w - 4, w):
        if i < 6:
            assert (
                json.loads((OUT / f"week{i}.json").read_text())["features"] == FEATURES
            )
            x, y = [np.load(OUT / f"{k}{i}.npy", mmap_mode="r") for k in ("x", "y")]
            t = pl.read_parquet(ROOT / f"groups{i}.parquet")["anchor"].to_numpy()
        else:
            with np.load(D / f"train{i}.npz") as f:
                x, y, t = f["x"], f["y"], f["t"]
        mask = eligible(y, t, start)
        xs.append(x[mask])
        ys.append(y[mask])
    model = fit(
        "X",
        np.concatenate(xs).reshape(-1, len(FEATURES)),
        np.concatenate(ys),
        P["rounds"],
        P["seed"],
    )
    model.save_model(str(D / f"ranker{w}.txt"))
    return model


def update(h, *arrays):
    for a in arrays:
        h.update(memoryview(np.ascontiguousarray(a)))


def week(w):
    start = START + 7 * w * DAY
    print("Fitting week", w, flush=True)
    model = train(w, start)
    capture = []
    q, cat, cats, knn, als, u, tt, z, _ = prepare(
        w, P["seed"], capture, reader=read, all_sessions=True
    )
    ticks = read("ticks")
    h = histories(ticks, q)
    u[
        ~q["visitorid"]
        .is_in(ticks.filter(pl.col("ts") < start)["visitorid"].unique().implode())
        .to_numpy()
    ] = 0
    day = start // DAY
    views = read("views")
    p1 = dense(views.filter(pl.col("d") == day - 1).select("itemid", "n").iter_rows())
    p7, p28 = [dict(cat.select("itemid", k).iter_rows()) for k in ("views7", "views28")]
    pop = [dense(p.items()) for p in (p7, p28)]
    c = dense((i, int(v) + 1) for i, v in cats.items())
    edges = defaultdict(dict)
    counts = (
        read("examples")
        .filter(pl.col("anchor") < start - GAP)
        .group_by("itemid", "dst")
        .len()
        .sort("itemid", "dst")
    )
    for a, b, n in counts.iter_rows():
        edges[a][b] = n
    index = hashlib.sha256()
    update(index, als, tt, counts.to_numpy(), c, p1, *pop)
    for item in sorted(knn):
        update(index, np.array([item, len(knn[item]), *knn[item]], dtype=np.int32))
    tower = hashlib.sha256()
    for val in capture[0].state_dict().values():
        update(tower, val.numpy())
    updates = read("updates").filter(pl.col("property") == "available")
    known = set(p7)
    union = set()
    rows = []
    xs = []
    ys = []
    ts = []
    candidates = hashlib.sha256()
    top = hashlib.sha256()
    active = [(v != 0).any(1) for v in (als, tt)]
    for d in range(day, day + 7):
        print("Scoring day", d - day + 1, flush=True)
        flags = dict(updates.filter(pl.col("d") < d).select("itemid", "v").iter_rows())
        known.update(views.filter(pl.col("d") == d - 1)["itemid"].to_list())
        pool = {i for i in known if flags.get(i) != "0"}
        union.update(pool)
        ids = np.array(sorted(pool))
        update(index, ids, np.array([flags.get(i) == "1" for i in ids]))
        base = Baselines(pool, cats, p7, p28, edges)
        head = set(base.order[: (len(pool) + 99) // 100])
        rr = np.flatnonzero(q["anchor"].to_numpy() // DAY == d)
        for block in range(0, len(rr), 2048):
            ix = rr[block : block + 2048]
            al, tw = [
                search(v, ids[ok[ids]], profiles[ix])
                for v, ok, profiles in zip((als, tt), active, (u, z), strict=True)
            ]
            col = Collector(w, "final")
            info = []
            for j, r in enumerate(ix):
                visitor, t, a, past, truth = q.row(int(r))
                b = base.recommend("B2", a)
                fallback = a not in known and a not in cats

                def valid(seq, a=a):
                    return [i for i in seq if i != a and i in pool][:100]

                src = {
                    "B1": [
                        i
                        for i in base.recommend("B1", a)
                        if a in cats and cats.get(i) == cats[a]
                    ],
                    "B2": [i for i in b if i in edges.get(a, {})],
                    "KNN": valid(knn[a]),
                    "ALS": valid(al[j]),
                    "TT": valid(tw[j]),
                }
                b0 = base.recommend("B0", a)
                cand = (
                    b0
                    if fallback
                    else list(dict.fromkeys(fuse(src.values()) + b0))[:100]
                )
                if fallback:
                    src = {k: [] for k in src}
                col.add(j, cand, src, edges.get(a, {}), flags, als, u[r], tt, z[r])
                info.append(
                    (
                        visitor,
                        t,
                        a,
                        past,
                        truth,
                        b,
                        fallback,
                        [i in pool for i in truth],
                        [[k for k, v in src.items() if i in v] for i in truth],
                    )
                )
            items = np.asarray(col.ids, np.int32)
            f = feature_matrix(
                items,
                q["itemid"].to_numpy()[ix],
                h[ix],
                q["past"].to_numpy()[ix],
                np.stack(col.rows),
                c,
                p1,
                *pop,
            )
            assert list(f) == FEATURES
            x = np.stack(list(f.values()), axis=-1, dtype=np.float32, casting="unsafe")
            score = predict(model, "X", x.reshape(-1, len(f))).reshape(items.shape)
            assert np.isfinite(score).all()
            order = ranking(score, items)
            update(candidates, items)
            for j, (
                visitor,
                t,
                a,
                past,
                truth,
                b,
                fallback,
                reachable,
                sources,
            ) in enumerate(info):
                pred = col.ids[j] if fallback else items[j, order[j]].tolist()
                for lst in [b, pred]:
                    if len(set(lst)) != 100 or a in lst or not pool.issuperset(lst):
                        raise ValueError("filter violation")
                update(top, np.array([visitor, t, *b[:10], *pred[:10]], np.int64))
                if truth and not fallback:
                    idx = items[j].argsort()
                    y = np.isin(items[j, idx], truth)
                    if y.any() and not y.all():
                        xs.append(x[j, idx])
                        ys.append(y.astype(np.uint8))
                        ts.append(t)
                rows.append(
                    (
                        visitor,
                        t,
                        past,
                        a not in p7,
                        a in p28 and p28[a] <= 5,
                        a not in cats,
                        fallback,
                        b[:10],
                        pred[:10],
                        sum(i in head for i in b[:10]),
                        sum(i in head for i in pred[:10]),
                        [b.index(i) + 1 if i in b else 0 for i in truth],
                        [pred.index(i) + 1 if i in pred else 0 for i in truth],
                        reachable,
                        sources,
                    )
                )
    assert len(rows) == len(q)
    np.savez(D / f"train{w}.npz", x=np.stack(xs), y=np.stack(ys), t=ts)
    pl.DataFrame(
        rows,
        schema="visitorid anchor past new rare unknown fallback b x bh xh br xr reachable sources".split(),
        orient="row",
        infer_schema_length=None,
    ).write_parquet(D / f"pred{w}.parquet")
    write(
        D / f"seal{w}.json",
        dict(
            start=utc(start),
            end=utc(start + 7 * DAY),
            catalog=len(union),
            violations=0,
            index=index.hexdigest(),
            tower=tower.hexdigest(),
            candidates=candidates.hexdigest(),
            top10=top.hexdigest(),
            files={
                f: digest(D / f)
                for f in [f"ranker{w}.txt", f"train{w}.npz", f"pred{w}.parquet"]
            },
        ),
    )


def main():
    arg = sys.argv[1]
    if arg == "lock":
        return lock()
    if arg == "export":
        return export()
    if arg.isdigit() and 6 <= int(arg) <= 9:
        return week(int(arg))
    assert arg == "replay" and json.loads(LOCK.read_text())["inputs"] == inputs()
    D.mkdir(parents=True, exist_ok=True)
    for task in ["export", "6", "7", "8", "9"]:
        if task == "export" and (D / "catalog9.parquet").exists():
            continue
        if task != "export" and (D / f"seal{task}.json").exists():
            continue
        subprocess.run(
            [sys.executable, "-u", "-m", "recsys.final_run", task], check=True
        )
    files = ["cart.parquet", "funnel.parquet", *[f"seal{w}.json" for w in range(6, 10)]]
    write(D / "complete.json", {f: digest(D / f) for f in files})


if __name__ == "__main__":
    main()
