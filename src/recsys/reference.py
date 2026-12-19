"""Independent streaming check over a development-only external sort."""

import csv
import json
import subprocess
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from recsys.windows import DAY, GAP, boundaries, segment, utc


def reference():
    file = Path("data/raw/events.csv")
    with file.open() as f:
        next(f)
        lo, hi, n = 10**16, 0, 0
        for line in f:
            ts = int(line.partition(",")[0])
            lo, hi, n = min(lo, ts), max(hi, ts), n + 1
    start, cut, end = boundaries(lo, hi)
    print(n, utc(lo), utc(hi), utc(start), utc(cut), utc(end))
    counts = Counter()
    daily = Counter()
    with TemporaryDirectory(dir="data") as tmp:
        path = Path(tmp) / "history"
        with file.open() as f, path.open("w") as out:
            next(f)
            for line in f:
                ts = int(line.partition(",")[0])
                if ts < cut:
                    out.write(line)
                    daily[utc(ts)[:10]] += 1
        print(
            "Development days",
            len(daily),
            "events",
            sum(daily.values()),
            "lowest volume",
            sorted(daily.items(), key=lambda x: x[1])[:5],
        )
        with subprocess.Popen(
            ["sort", "-S", "128M", "-T", tmp, "-t,", "-k2,2n", "-k1,1n", str(path)],
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            for _, visitor in groupby(csv.reader(proc.stdout), key=lambda r: r[1]):
                last, history, anchor = -GAP, 0, None
                for stamp, tick in groupby(visitor, key=lambda r: r[0]):
                    t = int(stamp)
                    if t - last >= GAP:
                        anchor = None
                    last = t
                    views = {r[3] for r in tick if r[2] == "view"}
                    if not views:
                        continue
                    if anchor is None:
                        anchor = t
                        w = (t - start) // (7 * DAY) + 1
                        key = (w, segment(history))
                        eligible = w >= 1
                        if eligible:
                            counts[key, "total"] += 1
                            if (t - start) % (14 * DAY) >= 14 * DAY - GAP:
                                counts[key, "purged"] += 1
                                eligible = False
                            elif len(views) > 1:
                                counts[key, "ambiguous"] += 1
                                eligible = False
                            else:
                                counts[key, "valid"] += 1
                                initial = views
                    elif eligible and t - anchor <= GAP and views - initial:
                        counts[key, "continued"] += 1
                        counts[key, "multi"] += int(len(views - initial) > 1)
                        eligible = False
                    history += len(views)
            assert proc.wait() == 0
    fields = ("total", "purged", "ambiguous", "valid", "continued", "multi")
    results = [
        dict(week=w, segment=seg, **{k: counts[(w, seg), k] for k in fields})
        for w, seg in sorted({key for key, _ in counts})
    ]
    Path("data/reference.json").write_text(json.dumps(results))
    print({k: sum(r[k] for r in results) for k in fields})


if __name__ == "__main__":
    reference()
