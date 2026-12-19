"""Rebuild bilingual GitHub figures from tracked aggregates. Standard library only."""

import json
from pathlib import Path
from html import escape

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE.parent / "reports" / f"{name}.json").read_text())


final = read("final")
scores = read("ltr")["overall"]
latency = read("ltr_latency")["p95_ms"]
ink = "#17344a"
teal = "#00786f"
slate = "#48657c"
blue = "#356ca5"


def start(title, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" role="img" aria-labelledby="title"><title id="title">{escape(title)}</title>',
        f'<rect width="1000" height="{height}" rx="16" fill="#f5f8fa"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]


def text(x, y, s, size=16, color=ink, bold=400, anchor="start"):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{escape(str(s))}</text>'


def rect(x, y, w, h, fill, r=6):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def save(name, lang, lines):
    (HERE / "assets" / f"{name}.{lang}.svg").write_text(
        "\n".join(lines + ["</g></svg>"]) + "\n"
    )


def build(lang):
    def tr(ru, en):
        return ru if lang == "ru" else en

    def fmt(n):
        return f"{n:,}".replace(",", tr(" ", ","))

    def dec(n, p=2):
        return f"{n:.{p}f}".replace(".", tr(",", "."))

    arch = start(tr("Обучение и выдача рекомендаций", "Training and serving"), 414)
    lanes = [
        (
            tr("01   ОБУЧЕНИЕ", "01   TRAINING"),
            [
                ("RetailRocket", tr("События и свойства", "Events and properties")),
                ("ClickHouse · chDB", tr("Сессии по времени", "Session boundaries")),
                ("Parquet · Polars", tr("Исторические срезы", "Point-in-time data")),
                (
                    tr("Обучение", "Weekly training"),
                    tr("Поиск и RankXENDCG", "Retrieval and RankXENDCG"),
                ),
            ],
        ),
        (
            tr("02   СНИМОК В ПАМЯТИ", "02   IN-MEMORY SNAPSHOT"),
            [
                ("FastAPI", tr("Товар и история", "Item and history")),
                (tr("Пять источников", "Five sources"), "B1 · B2 · BM25 · ALS · TT"),
                ("RRF → 100", tr("Фильтры и признаки", "Filters and features")),
                ("LightGBM → 10", tr("Товары и источники", "Items and sources")),
            ],
        ),
    ]
    for i, (label, nodes) in enumerate(lanes):
        y = 53 + i * 161
        arch.append(text(24, y - 21, label, 15, blue if i == 0 else teal, 700))
        for j, (title, sub) in enumerate(nodes):
            x = 24 + 243 * j
            arch.extend(
                [
                    rect(x, y, 222, 76, "#e1ebf6" if i == 0 else "#d9efec", 10),
                    text(x + 111, y + 31, title, 17, ink, 700, "middle"),
                    text(x + 111, y + 56, sub, 14, ink, 400, "middle"),
                ]
            )
            if j < 3:
                arch.append(text(x + 232, y + 44, "→", 19, slate, 700, "middle"))
    arch += [
        '<path d="M864 129v30H390v48" stroke="#48657c" stroke-width="2" fill="none"/><path d="m384 204 6 9 6-9" fill="#48657c"/>',
        text(
            622,
            150,
            tr("Релиз · модель, векторы, каталог", "Release · model, vectors, catalog"),
            14,
            slate,
            400,
            "middle",
        ),
        rect(24, 311, 951, 82, ink, 10),
        text(42, 342, tr("Резерв", "Fallback"), 16, "#83e3d4", 700),
        text(
            186,
            342,
            tr(
                "Сбой модели → порядок RRF   ·   Сбой индекса → переходы B2 или популярные B0",
                "Ranker failure → RRF order   ·   Index failure → B2 transitions or B0 popularity",
            ),
            16,
            "white",
        ),
        text(42, 373, "Prometheus", 16, "#83e3d4", 700),
        text(
            186,
            373,
            tr(
                "Задержка, ошибки, маршруты, покрытие каталога и возраст снимка",
                "Latency, errors, routes, catalog coverage and snapshot age",
            ),
            16,
            "white",
        ),
    ]
    save("architecture", lang, arch)

    losses = final["losses"]
    total = sum(losses.values())
    title = tr("Что произошло с целевыми товарами", "Where target items ended up")
    lines = start(title, 300) + [
        text(24, 35, title, 22, ink, 700),
        text(975, 35, fmt(total) + tr(" целей", " targets"), 16, slate, 400, "end"),
    ]
    names = [
        ("catalog", "Вне каталога", "Outside catalog"),
        ("missing", "Не найдены источниками", "Missing from retrieval"),
        ("fusion", "Потеряны при слиянии", "Dropped at fusion"),
        ("rank", "Позиции 11–100", "Ranks 11–100"),
        ("hit", "Попали в топ-10", "Reached top 10"),
    ]
    for j, (key, ru, en) in enumerate(names):
        y = 63 + 46 * j
        n = losses[key]
        lines.extend(
            [
                text(24, y + 17, tr(ru, en), 17),
                rect(307, y, 464, 20, "#e3ebf1"),
                rect(
                    307,
                    y,
                    round(464 * n / max(losses.values()), 2),
                    20,
                    teal if j == 4 else blue,
                ),
                text(871, y + 17, fmt(n), 17, ink, 700, "end"),
                text(974, y + 17, dec(100 * n / total) + "%", 16, slate, 400, "end"),
            ]
        )
    save("targets", lang, lines)

    title = tr(
        "Прирост NDCG@10 по числу прошлых просмотров",
        "NDCG@10 gain by prior view count",
    )
    lines = start(title, 282) + [
        text(24, 35, title, 21, ink, 700),
        text(24, 66, tr("Просмотры", "Views"), 15, slate),
        text(223, 66, tr("Запросы", "Queries"), 15, slate, 400, "end"),
        text(
            974, 66, tr("Эффект и 95% ДИ", "Estimate and 95% CI"), 15, slate, 400, "end"
        ),
    ]

    def pos(v):
        return round(262 + v * 3100, 2)

    for t in (0, 0.05, 0.10, 0.15):
        lines.extend(
            [
                rect(pos(t), 78, 1, 170, "#bcd0dc", 0),
                text(pos(t), 268, dec(t), 14, slate, 400, "middle"),
            ]
        )
    for j, key in enumerate(["0", "1–5", "6–20", "21+"]):
        r = final["segments"][key]
        lo, hi = r["ci"]["gain"]
        v = r["delta"][0]
        y = 99 + 43 * j
        lines.extend(
            [
                text(24, y + 5, key, 17),
                text(223, y + 5, fmt(r["n"]), 16, slate, 400, "end"),
                rect(pos(lo), y - 2, round(pos(hi) - pos(lo), 2), 4, teal),
                f'<circle cx="{pos(v)}" cy="{y}" r="6" fill="{teal}"/>',
                text(
                    974,
                    y + 5,
                    f"+{dec(v, 4)}  [{dec(lo, 4)} – {dec(hi, 4)}]",
                    15,
                    ink,
                    400,
                    "end",
                ),
            ]
        )
    save("segments", lang, lines)

    title = tr("Качество и задержка на разработке", "Development quality and latency")
    lines = start(title, 353) + [
        text(24, 34, title, 22, ink, 700),
        text(
            24,
            62,
            tr(
                "Одна сотня кандидатов на запрос · локальный p95 без HTTP, мс",
                "Same 100 candidates per query · local p95 excluding HTTP, ms",
            ),
            16,
            slate,
        ),
        text(24, 95, "NDCG@10", 14, slate, 700),
    ]

    def px(t):
        return round(123 + (t - 1.85) * 2400, 2)

    def py(s):
        return round(282 - (s - 0.21) * 10000, 2)

    for t in (1.85, 1.9, 1.95, 2, 2.05, 2.1, 2.15, 2.2):
        lines.extend(
            [
                rect(px(t), 102, 1, 192, "#c9dae4", 0),
                text(px(t), 317, dec(t), 14, slate, 400, "middle"),
            ]
        )
    for s in (0.21, 0.215, 0.22, 0.225):
        lines.extend(
            [
                rect(123, py(s), 840, 1, "#c9dae4", 0),
                text(103, py(s) + 5, dec(s, 3), 14, slate, 400, "end"),
            ]
        )
    for key, label, dx, dy in [
        ("X", "RankXENDCG", -54, 29),
        ("L", "LambdaRank", 14, -8),
        ("P1", "LightGBM Binary", 20, 10),
        ("C", "CatBoost YetiRank", -12, -12),
        ("P0", "Logistic Regression", 14, -9),
    ]:
        x, y = px(latency[key]), py(scores[key]["ndcg"])
        color = teal if key == "X" else blue
        lines.extend(
            [
                f'<circle cx="{x}" cy="{y}" r="7" stroke="white" stroke-width="2" fill="{color}"/>',
                text(
                    x + dx,
                    y + dy,
                    label,
                    15,
                    color,
                    700,
                    "end" if key == "C" else "start",
                ),
            ]
        )
    lines.append(text(970, 342, tr("p95, мс", "p95, ms"), 14, slate, 700, "end"))
    save("tradeoff", lang, lines)


if __name__ == "__main__":
    for lang in ("ru", "en"):
        build(lang)
