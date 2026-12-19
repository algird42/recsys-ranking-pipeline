from datetime import UTC, datetime

DAY = 86400000
GAP = 1800000


def utc(t):
    return datetime.fromtimestamp(t / 1000, tz=UTC).isoformat()


def boundaries(first, last):
    end = last // DAY * DAY
    holdout = end - 28 * DAY
    start = holdout - 42 * DAY
    if start - first < 49 * DAY:
        raise ValueError("Insufficient warm-up")
    return start, holdout, end


def segment(n):
    return "0" if not n else "1–5" if n <= 5 else "6–20" if n <= 20 else "21+"
