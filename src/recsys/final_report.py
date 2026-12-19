"""Score a complete replay once, then render from committed aggregates offline."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import polars as pl
from recsys.evaluation import DISCOUNT, ideal

from recsys import replay_store as store
from recsys.final_run import LOCK, D, P, inputs
from recsys.release import digest

REPORT = Path("reports/final.json")
TEXT = REPORT.with_suffix(".md")


def paired(visitors, values, replicates=2000, seed=42):
    """Sample complete visitors. Retain the query denominator in every draw."""
    _, idx = np.unique(visitors, return_inverse=True)
    n = np.bincount(idx)
    totals = np.column_stack([np.bincount(idx, weights=col) for col in values.T])
    rng = np.random.default_rng(seed)
    means = []
    for offset in range(0, replicates, 32):
        draw = rng.integers(len(n), size=(min(32, replicates - offset), len(n)))
        means.append(totals[draw].sum(axis=1) / n[draw].sum(axis=1)[:, None])
    return np.quantile(np.vstack(means), [0.025, 0.975], axis=0).T.tolist()


def metrics(ranks):
    hits = [r for r in ranks if 0 < r <= 10]
    return (
        sum(DISCOUNT[r - 1] for r in hits) / ideal(len(ranks)),
        int(bool(hits)),
        sum(r > 0 for r in ranks) / len(ranks),
        ideal(sum(r > 0 for r in ranks)) / ideal(len(ranks)),
    )


def summary(vis, values):
    b, x = values[:, 0, :], values[:, 1, :]
    diff = x - b
    ci = paired(
        vis,
        np.column_stack([b[:, 0], x[:, 0], diff[:, 0], diff[:, 1], diff[:, 2]]),
        P["replicates"],
        P["seed"],
    )
    return dict(
        n=len(vis),
        visitors=len(np.unique(vis)),
        b=b.mean(0).tolist(),
        x=x.mean(0).tolist(),
        delta=diff.mean(0).tolist(),
        ci=dict(zip(["b", "x", "gain", "hr", "recall"], ci, strict=True)),
    )


def gates(lo, ratio, latency, violations):
    return dict(
        quality=bool(lo > P["min_gain_exclusive"]),
        coverage=bool(ratio >= P["min_coverage_ratio"]),
        latency=bool(latency <= P["max_p95_ms"]),
        filters=bool(violations <= P["max_filter_violations"]),
    )


def published():
    archive = json.loads(Path("reports/archive_integrity.json").read_text())
    if digest(LOCK) != archive["lock"] or digest(REPORT) != archive["report"]:
        raise ValueError("Published lock or report changed")
    result = json.loads(REPORT.read_text())
    if result["lock"] != digest(LOCK):
        raise ValueError("Report belongs to another protocol")
    return result


def verify_archive():
    """The original run used the source tree at the commit in its published lock."""
    lock = json.loads(LOCK.read_text())
    for name, value in lock["inputs"].items():
        if name.startswith(("src/", "sql/")):
            blob = subprocess.check_output(["git", "show", f"{lock['commit']}:{name}"])
            actual = hashlib.sha256(blob).hexdigest()
        else:
            actual = digest(Path(name))
        if actual != value:
            raise ValueError(f"Original input changed: {name}")
    archive = json.loads(Path("reports/archive_integrity.json").read_text())
    names = store.EXPORTS | {"complete.json"}
    for w in store.WEEKS:
        names.update(store.outputs(w) | {f"seal{w}.json"})
    store.verify_files(D, archive["files"], names)
    store.verify_files(
        D,
        json.loads((D / "complete.json").read_text()),
        {"cart.parquet", "funnel.parquet", *[f"seal{w}.json" for w in store.WEEKS]},
    )


def collect(root=None):
    if root is None:
        verify_archive()
    else:
        store.stages(root)

    def read(name):
        return pl.read_parquet(
            (D if root is None else root / "export") / f"{name}.parquet"
        )

    seals = []
    for w in store.WEEKS:
        folder = D if root is None else root / str(w)
        seal = json.loads((folder / f"seal{w}.json").read_text())
        store.verify_files(folder, seal["files"], store.outputs(w))
        seals.append(seal)
    totals = read("funnel").row(0, named=True)
    cart = read("cart")
    losses = Counter()
    unique = Counter()
    weeks = []
    samples = []
    groups = []
    ncart = 0
    cart_hits = np.zeros(2, dtype=int)
    fallback = 0
    offset = 0
    for i, seal in enumerate(seals):
        df = pl.read_parquet(
            (D if root is None else root / str(i + 6)) / f"pred{i + 6}.parquet"
        )
        block = cart.slice(offset, len(df))
        if not df.select("visitorid", "anchor").equals(
            block.select("visitorid", "anchor")
        ):
            raise ValueError("Cart keys do not match prediction order")
        offset += len(df)
        shown = [set(), set()]
        heads = np.zeros(2)
        start = len(samples)
        for row, targets in zip(df.iter_rows(), block["cart"].to_list(), strict=True):
            v, t, past, new, rare, unknown, fb, b, x, bh, xh, br, xr, reach, sources = (
                row
            )
            fallback += fb
            if targets:
                ncart += 1
                cart_hits += [bool(set(targets).intersection(lst)) for lst in (b, x)]
            if not br:
                continue
            groups.append((v, i, past, new, rare, unknown))
            samples.append([metrics(br), metrics(xr)])
            heads += [bh, xh]
            for s, lst in zip(shown, (b, x), strict=True):
                s.update(lst)
            for r, ok, src in zip(xr, reach, sources, strict=True):
                if not ok:
                    if r:
                        raise ValueError("Unavailable target has a rank")
                    key = "catalog"
                elif r:
                    key = "hit" if r <= 10 else "rank"
                elif not src:
                    key = "missing"
                else:
                    key = "fusion"
                losses[key] += 1
                if len(src) == 1:
                    unique[src[0]] += 1
        n = len(samples) - start
        weeks.append(
            dict(
                begin=seal["start"][:10],
                all=len(df),
                n=n,
                coverage=[len(s) / seal["catalog"] for s in shown],
                head=(heads / (10 * n)).tolist(),
            )
        )
    if sum(losses.values()) != read("queries")["truth"].list.len().sum():
        raise ValueError("Target loss counts do not reconcile")
    if not (offset == len(cart) == totals["total"] - totals["ambiguous"]):
        raise ValueError("Incomplete request population")
    values = np.asarray(samples)
    visitor, week, past, new, rare, unknown = np.asarray(groups).T
    whole = summary(visitor, values)
    for i, w in enumerate(weeks):
        mask = week == i
        w["ndcg"] = values[mask, :, 0].mean(0).tolist()
        w["without"] = float(np.diff(values[~mask, :, 0], axis=1).mean())
    masks = {
        "0": past == 0,
        "1–5": (past >= 1) & (past <= 5),
        "6–20": (past >= 6) & (past <= 20),
        "21+": past >= 21,
        "Новая карточка": new == 1,
        "Редкая карточка": rare == 1,
        "Категория неизвестна": unknown == 1,
    }
    segments = {
        key: summary(visitor[mask], values[mask])
        for key, mask in masks.items()
        if mask.any()
    }
    coverage = np.mean([w["coverage"] for w in weeks], axis=0)
    ratio = float(coverage[1] / coverage[0])
    arm = next(
        a
        for a in json.loads(Path("reports/http_load.json").read_text())["arms"]
        if a["arm"] == "X-8"
    )
    latency = median(r["p95"] for r in arm["runs"])
    violations = sum(s["violations"] for s in seals)
    checks = gates(whole["ci"]["gain"][0], ratio, latency, violations)
    return dict(
        lock=digest(LOCK) if root is None else root.name,
        seals=seals,
        all=offset,
        **totals,
        fallback=fallback,
        weeks=weeks,
        whole=whole,
        segments=segments,
        coverage=coverage.tolist(),
        ratio=ratio,
        head=np.mean([w["head"] for w in weeks], axis=0).tolist(),
        losses=losses,
        unique=unique,
        hits_per_1000=(values[:, :, 1].sum(0) * 1000 / offset).tolist(),
        cart_n=ncart,
        cart_hits=cart_hits.tolist(),
        latency=latency,
        violations=violations,
        checks=checks,
        admit=all(checks.values()),
    )


def interval(vals):
    return f"[{vals[0]:+.5f}, {vals[1]:+.5f}]"


def render(a):
    s = a["whole"]
    b, x = s["b"][0], s["x"][0]
    ci = s["ci"]
    verdict = (
        "Допустить Full Hybrid + RankXENDCG к контролируемому A/B-тесту против B2"
        if a["admit"]
        else "Оставить B2 и отложить A/B-тест"
    )

    def status(key):
        return "пройден" if a["checks"][key] else "не пройден"

    out = [
        f"""# Последние 28 полных суток RetailRocket

**{verdict}.** На запросах с продолжением средний NDCG@10 изменился с {b:.5f} до {x:.5f}. Абсолютная разница {x - b:+.5f}, парный 95% интервал {interval(ci["gain"])}. Относительное изменение {x / b - 1:+.2%}.

С 21 августа по 17 сентября 2015 года включительно получено {a["total"]:,} сессий с просмотром после отсечения последних 30 минут. У {a["ambiguous"]:,} ({a["ambiguous"] / a["total"]:.3%}) было несколько первых карточек одновременно. Из {a["all"]:,} однозначных запросов {s["n"]:,} ({s["n"] / a["all"]:.2%}) имели продолжение. На них наблюдалось {s["visitors"]:,} разных visitorid. В {a["fallback"]:,} запросах претендент вернул B0 по правилу неизвестной карточки.

## Проверка заранее заданных условий

| Условие | Получено | Итог |
|---|---:|---|
| Нижняя граница 95% ДИ прироста > 0,002 | {ci["gain"][0]:+.5f} | {status("quality")} |
| Покрытие относительно B2 ≥ 90% | {a["ratio"]:.2%} | {status("coverage")} |
| p95 при 8 клиентах ≤ 100 мс | {a["latency"]:.2f} мс | {status("latency")} |
| Нарушения фильтров = 0 | {a["violations"]} | {status("filters")} |

Задержка взята из [теста HTTP на этапе 5](serving.md) на известных товарах. Это медиана трёх p95 на одном стенде. На финальном окне проверялась пакетная выдача. Для каждого запроса обе сотни проверены на уникальность, отсутствие текущего товара и принадлежность разрешённому дневному каталогу.

## Качество и охват

| Метрика | B2 | Hybrid + X | Разница и 95% ДИ |
|---|---:|---:|---:|"""
    ]
    for i, (name, key) in enumerate(
        [("NDCG@10", "gain"), ("HR@10", "hr"), ("Recall@100", "recall")]
    ):
        out.append(
            f"| {name} | {s['b'][i]:.5f} | {s['x'][i]:.5f} | {s['delta'][i]:+.5f} {interval(ci[key])} |"
        )
    for title, pair, fmt in [
        ("Идеальная перестановка сотни", [s[k][3] for k in ("b", "x")], ".5f"),
        ("Среднее недельное покрытие", a["coverage"], ".2%"),
        ("Доля показов топ-1% популярных", a["head"], ".2%"),
        ("Попадания на 1 000 запросов", a["hits_per_1000"], ".2f"),
        (
            "HR@10 по добавлениям в корзину",
            [h / a["cart_n"] for h in a["cart_hits"]],
            ".2%",
        ),
    ]:
        out.append(f"| {title} | {pair[0]:{fmt}} | {pair[1]:{fmt}} | — |")
    out.append(f"""
Покрытие — число различных товаров в десятках за неделю относительно объединения дневных каталогов. Доля показов популярных товаров усредняется по неделям. Для попаданий на тысячу все запросы без продолжения получили ноль. Диагностика корзины охватывает {a["cart_n"]:,} запросов с добавлением другой карточки в той же сессии за 30 минут. Это совпадение рекомендаций с историческими действиями, причинный эффект на конверсию неизвестен.

## Устойчивость во времени

| Начало UTC | С продолжением | B2 | Hybrid + X | Δ | Δ без недели | Покрытие B2 / X |
|---|---:|---:|---:|---:|---:|---:|""")
    for w in a["weeks"]:
        v, z = w["ndcg"]
        out.append(
            f"| {w['begin']} | {w['n']:,} | {v:.5f} | {z:.5f} | {z - v:+.5f} | {w['without']:+.5f} | {w['coverage'][0]:.1%} / {w['coverage'][1]:.1%} |"
        )
    out.append("""
Столбец «Δ без недели» исключает неделю из оценки, сохраняя исходные модели. Общая метрика взвешивает запросы одинаково. Недели с большим трафиком влияют сильнее.

## Сегменты по истории и текущей карточке

![Прирост и парные интервалы](final.svg)

| Сегмент | Запросы | Доля | B2 | Hybrid + X | Δ NDCG@10 и 95% ДИ |
|---|---:|---:|---:|---:|---:|""")
    for name in [
        "0",
        "1–5",
        "6–20",
        "21+",
        "Новая карточка",
        "Редкая карточка",
        "Категория неизвестна",
    ]:
        r = a["segments"][name]
        out.append(
            f"| {name} | {r['n']:,} | {r['n'] / s['n']:.1%} | {r['b'][0]:.5f} | {r['x'][0]:.5f} | {r['delta'][0]:+.5f} {interval(r['ci']['gain'])} |"
        )
    losses = a["losses"]
    total = sum(losses.values())
    out.append(f"""
Первые четыре строки разделяют запросы по числу прошлых просмотров visitorid. Ноль означает отсутствие наблюдаемой истории. Последние три сегмента могут пересекаться. На начало недели у новой карточки нет просмотров, у редкой известной их не более пяти за 28 дней, у карточки с неизвестной категорией нет значения categoryid. Срезы описательные, без поправки на множественные сравнения и выбора нового маршрута.

## Куда попали {total:,} целевых товаров

| Итог для Hybrid + X | Целей | Доля |
|---|---:|---:|""")
    for key, label in [
        ("catalog", "Вне разрешённого каталога"),
        ("missing", "Нет у источников и в резерве сотни"),
        ("fusion", "Потеряны при сокращении до 100"),
        ("rank", "Позиции 11–100"),
        ("hit", "Позиции 1–10"),
    ]:
        n = losses.get(key, 0)
        out.append(f"| {label} | {n:,} | {n / total:.2%} |")
    out.append(
        "\nДоля всех целей, найденных ровно одним источником до слияния (без глобального дополнения B0) — "
        + ", ".join(
            f"{key} {a['unique'].get(key, 0) / total:.2%}"
            for key in ["B1", "B2", "KNN", "ALS", "TT"]
        )
        + "."
    )
    out.append("""
## Как проверяли

[Протокол](../configs/final.toml) и [хеши входов](final_lock.json) зафиксированы до расчёта. Раз в неделю обучение по прошлым данным, включая уже завершённые недели. Ранжировщик использует четыре недели исторических групп с 30-минутным зазором и 48 деревьев по медиане разработки. Для каталога ежедневное обновление, для категории и популярности недельное. ALS доступен только при наличии профиля до начала недели. Архив обучения первых недель наследует политику разработки. Последующие группы созданы с правилами API. Итог пересчитан после сохранения четырёх манифестов.

Цель — все отличные от текущей карточки товары на первой подходящей метке времени в пределах 30 минут той же сессии. Недоступные цели остаются в IDCG. Для 2 000 парных повторов выбираем visitorid с возвращением, переносим все его запросы вместе и заново делим сумму на число запросов. Приведены квантили 2,5% и 97,5%, seed 42. Такой интервал не охватывает все общие временные шоки. Наблюдаемые просмотры зависят от исторической экспозиции.

[Агрегаты и хеши недель](final.json) · [Инструкция](../docs/final.md)""")
    return "\n".join(out) + "\n"


def forest(a):
    """Fixed row order, linear axis and two-sided intervals."""
    from math import ceil, floor

    rows = [("Все запросы с целью", a["whole"])] + [
        (k, a["segments"][k])
        for k in (
            "0",
            "1–5",
            "6–20",
            "21+",
            "Новая карточка",
            "Редкая карточка",
            "Категория неизвестна",
        )
    ]
    low = min(0, floor(min(r["ci"]["gain"][0] for _, r in rows) * 100))
    high = max(1, ceil(max(r["ci"]["gain"][1] for _, r in rows) * 100))

    def pos(v):
        return 246 + (100 * v - low) * 460 / (high - low)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="452" viewBox="0 0 1000 452" role="img" aria-labelledby="title">',
        '<title id="title">Прирост NDCG@10 относительно B2 по сегментам с 95% интервалами</title>',
        '<rect width="1000" height="452" rx="14" fill="#f7fafc"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#18324a" font-size="15">',
        '<text x="20" y="32" font-weight="bold" font-size="20">Δ NDCG@10 · Full Hybrid + RankXENDCG против B2</text>',
        '<text x="20" y="59" font-size="14">История просмотров</text><text x="750" y="59" font-size="14">Эффект и 95% ДИ</text>',
    ]
    for i in range(low, high + 1, max(1, ceil((high - low) / 7))):
        x = pos(i / 100)
        lines.append(
            f'<path d="M{x:.1f} 76v308" stroke="#d7e2ea"/><text x="{x:.1f}" y="405" font-size="12" text-anchor="middle">{i / 100:.2f}</text>'
        )
    lines.append(
        f'<path d="M{pos(0):.1f} 76v308" stroke="#718397" stroke-width="1.5"/>'
    )
    for j, (label, r) in enumerate(rows):
        y = 92 + 39 * j
        gain = r["delta"][0]
        lo, hi = r["ci"]["gain"]
        color = "#0a756b" if lo > 0 else "#ae540e"
        lines.append(
            f'<text x="20" y="{y + 5}">{label}</text><path d="M{pos(lo):.2f} {y}H{pos(hi):.2f}" stroke="{color}" stroke-width="4" stroke-linecap="round"/><circle cx="{pos(gain):.2f}" cy="{y}" r="6" fill="{color}" stroke="white"/><text x="750" y="{y + 5}" font-size="13" font-family="monospace">{gain:+.4f} [{lo:+.4f}, {hi:+.4f}]</text>'
        )
    lines.append(
        '<path d="M20 268H976" stroke="#c3d2de"/><text x="20" y="435" font-size="13">21 августа — 17 сентября 2015 · Парный bootstrap по посетителям · 2 000 повторов</text></g></svg>'
    )
    return "\n".join(lines) + "\n"


def compare_replay(result, expected):
    # Compare model files directly. Parquet and NPZ encoding can vary, so
    # compare their logical results after validating each run's own checksums.
    for w, actual, original in zip(
        store.WEEKS, result["seals"], expected["seals"], strict=True
    ):
        name = f"ranker{w}.txt"
        if actual["files"][name] != original["files"][name]:
            raise ValueError(f"Ranker differs for week {w}")
    for key in (
        "index",
        "tower",
        "candidates",
        "top10",
        "start",
        "end",
        "catalog",
        "violations",
    ):
        if [s[key] for s in result["seals"]] != [s[key] for s in expected["seals"]]:
            raise ValueError(f"Weekly replay differs: {key}")

    def stats(record):
        return {k: v for k, v in record.items() if k not in ("lock", "seals")}

    if stats(result) != stats(expected):
        raise ValueError("Recomputed statistics differ")


def main():
    expected = published()
    if sys.argv[1:] == ["verify"]:
        if (
            collect() != expected
            or render(expected) != TEXT.read_text()
            or forest(expected) != TEXT.with_suffix(".svg").read_text()
        ):
            raise ValueError("Recomputed aggregates or published figures differ")
        print("Verified original archive and aggregate report")
    elif sys.argv[1:] == ["replay-verify"]:
        root = store.selected(inputs)
        with store.exclusive(root):
            result = collect(root)
            compare_replay(result, expected)
        print(f"Verified logical outputs and statistics for {root}")
    elif not sys.argv[1:]:
        TEXT.write_text(render(expected))
        TEXT.with_suffix(".svg").write_text(forest(expected))
        print(
            "Rendered published results only. Use make replay-verify to check a new run."
        )
    else:
        raise SystemExit("Expected verify, replay-verify or no arguments")


if __name__ == "__main__":
    main()
