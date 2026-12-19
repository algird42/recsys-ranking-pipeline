"""Score a complete replay once, then render from committed aggregates offline."""

from collections import Counter
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
import polars as pl
from recsys.final_run import D, LOCK, P, inputs, read, write
from recsys.release import digest
from recsys.evaluation import ideal, DISCOUNT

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


def validate():
    if not (D / "complete.json").exists():
        raise ValueError("incomplete replay")
    if inputs() != json.loads(LOCK.read_text())["inputs"]:
        raise ValueError("lock mismatch")
    complete = json.loads((D / "complete.json").read_text())
    for name, value in complete.items():
        if digest(D / name) != value:
            raise ValueError(name)
    seals = []
    for w in range(6, 10):
        seal = json.loads((D / f"seal{w}.json").read_text())
        for name, value in seal["files"].items():
            if digest(D / name) != value:
                raise ValueError(name)
        seals.append(seal)
    return seals


def collect():
    seals = validate()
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
        df = read(f"pred{i + 6}")
        block = cart.slice(offset, len(df))
        assert df.select("visitorid", "anchor").equals(
            block.select("visitorid", "anchor")
        )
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
                    assert not r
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
    assert sum(losses.values()) == read("queries")["truth"].list.len().sum()
    assert offset == len(cart) == totals["total"] - totals["ambiguous"]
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
        lock=digest(LOCK),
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
    from math import floor, ceil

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


def main():
    if sys.argv[1:] == ["verify"]:
        expected = json.loads(REPORT.read_text())
        if collect() != expected or render(expected) != TEXT.read_text():
            raise ValueError("Recomputed aggregates or report differ")
        print("Verified all four weeks and aggregate report")
        return
    if not REPORT.exists():
        write(REPORT, collect())
    a = json.loads(REPORT.read_text())
    assert a["lock"] == digest(LOCK)
    TEXT.write_text(render(a))
    TEXT.with_suffix(".svg").write_text(forest(a))


if __name__ == "__main__":
    main()
