"""Publish aggregate metrics only. Raw rankings stay in data/evaluation."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from recsys.compare import interval
from recsys.slices import AUDIT, ROOT

from recsys.chart import heatmap
from recsys.retrieve import MODELS

REPORT = Path("reports")
PRIMARY = ["B1", "B2", "KNN", "ALS", "TT", "H12", "H"]
CONTRASTS = [
    ("H", "B1"),
    ("H", "B2"),
    ("H", "H12"),
    ("H", "H-noKNN"),
    ("H", "H-noALS"),
    ("H", "H-noTT"),
    ("ALS", "B2"),
    ("TT", "B1"),
]


def aggregate(frame, ci=True):
    out = {
        "requests": frame.height,
        "visitors": frame["visitor"].n_unique(),
        "als": frame["als_active"].mean(),
        "knn": frame["knn_active"].mean(),
        "union": frame["union"].mean(),
    }
    for m in MODELS:
        out[m] = {
            k: frame[m + "_" + k].mean() for k in ["ndcg", "hr", "recall", "oracle"]
        }
    hits = np.column_stack([frame[m + "_recall"].to_numpy() > 0 for m in PRIMARY[:5]])
    out["overlap"] = (hits.astype("int64").T @ hits).tolist()
    out["exclusive"] = hits[hits.sum(axis=1) == 1].sum(axis=0).tolist()
    if ci:
        contrasts = {
            f"{a} vs {b} {metric}": (
                pl.col(a + "_" + metric) - pl.col(b + "_" + metric)
            )
            for a, b in CONTRASTS
            for metric in ("recall", "ndcg")
        }
        out["ci"] = interval(frame.select("visitor", **contrasts), list(contrasts))
    return out


def compute():
    q = pl.concat([pl.read_parquet(ROOT / f"retrieval{w}.parquet") for w in range(6)])
    assert q.height == sum(x["continued"] for x in AUDIT["funnel"])
    assert q.unique(["visitor", "anchor"]).height == q.height
    q = q.with_columns(
        segment=pl.when(pl.col("past") == 0)
        .then(pl.lit("0"))
        .when(pl.col("past") <= 5)
        .then(pl.lit("1–5"))
        .when(pl.col("past") <= 20)
        .then(pl.lit("6–20"))
        .otherwise(pl.lit("21+"))
    )
    data = {"overall": aggregate(q), "segments": {}, "weeks": [], "folds": []}
    for s in ["0", "1–5", "6–20", "21+"]:
        part = q.filter(pl.col("segment") == s)
        assert part.height == sum(
            x["continued"] for x in AUDIT["funnel"] if x["segment"] == s
        )
        data["segments"][s] = aggregate(part)
    for w in range(6):
        result = aggregate(q.filter(pl.col("week") == w + 1), False)
        result["profile"] = json.loads((ROOT / f"profile{w}.json").read_text())
        data["weeks"].append(result)
    for f in range(3):
        data["folds"].append(
            aggregate(q.filter(pl.col("week").is_in([f * 2 + 1, f * 2 + 2])), False)
        )
    data["eligible_ALS"] = aggregate(q.filter(pl.col("als_active")), False)
    (REPORT / "retrieval.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    return data


def render(d):
    lines = []
    add = lines.append

    def pct(x):
        return f"{100 * x:.2f}%"

    def ci(a, b, metric="recall", r=None):
        v, l, h = (r or base)["ci"][f"{a} vs {b} {metric}"]
        return f"{v:+.4f} [{l:+.4f}, {h:+.4f}]"

    def table(headers, rows):
        add("| " + " | ".join(headers) + " |")
        add("|---|" + "---:|" * (len(headers) - 1))
        for row in rows:
            add("| " + " | ".join(map(str, row)) + " |")
        add("")

    base = d["overall"]
    weeks = d["weeks"]
    add("# Какие источники оставить для ранжирования?\n")
    heatmap(d["segments"])
    add(
        "**Для Learning to Rank выбираем полный гибрид H.** Он лидирует по Recall@100 во всех четырёх сегментах и шести неделях среди основных вариантов. Контроль H12 объединяет только категорию и переходы. Поиск выигрывает от добавления Two-Tower, но его голос ухудшает NDCG первой десятки. На следующем этапе стоит проверить TT как источник кандидатов с отдельным признаком ранга.\n"
    )
    add("![Recall по сегментам](retrieval.svg)\n")
    add(
        "B1 — популярность в категории, B2 — направленные переходы. KNN означает Item-KNN с BM25, TT — Two-Tower. H объединяет B1, B2, KNN, ALS и TT.\n"
    )
    add(
        "На этапе поиска основной показатель — Recall@100. NDCG@10 характеризует порядок до обучаемого ранжирования. Столбец «Потолок» показывает NDCG@10 при идеальной перестановке уже найденных кандидатов.\n"
    )
    add(
        f"Проверка на {base['requests']:,} запросах с продолжением от {base['visitors']:,} посетителей за 10 июля — 20 августа 2015 года. Шесть недель, три последовательных окна. Все модели работают с ежедневным каталогом. Для B1 и B2 отдельно проверено совпадение NDCG, HR и Recall с [этапом 2](baseline.md) на каждом запросе. Финальный период исключён.\n"
    )
    table(
        ["Источник", "Recall@100", "NDCG@10", "HR@10", "Потолок", "Покрытие¹"],
        [
            [
                m,
                pct(base[m]["recall"]),
                f"{base[m]['ndcg']:.5f}",
                pct(base[m]["hr"]),
                f"{base[m]['oracle']:.5f}",
                pct(np.mean([w["profile"]["coverage"][m] for w in weeks])),
            ]
            for m in PRIMARY
        ],
    )
    add(
        "¹ Средняя недельная доля уникальных товаров в первых десяти позициях среди товаров, допущенных хотя бы в один день недели. Здесь экспозиция рассчитана только на запросах с продолжением. На этапе 2 экспозиция включала все сессии, поэтому сравнивать покрытие между отчётами напрямую нельзя.\n"
    )
    for key in ["recall", "ndcg"]:
        add(
            "## "
            + ("Recall@100" if key == "recall" else "NDCG@10")
            + " по числу предыдущих просмотров\n"
        )
        table(
            ["История", "Запросы", *PRIMARY],
            [
                [s, r["requests"], *[f"{r[m][key]:.4f}" for m in PRIMARY]]
                for s, r in d["segments"].items()
            ],
        )
    add("## Где доступна персонализация\n")
    table(
        [
            "История",
            "Есть соседи",
            "Активен ALS",
            "Δ ALS − B2, Recall и 95% ДИ",
            "Δ H − H без ALS, Recall и 95% ДИ",
        ],
        [
            [
                s,
                pct(r["knn"]),
                pct(r["als"]),
                ci("ALS", "B2", r=r),
                ci("H", "H-noALS", r=r),
            ]
            for s, r in d["segments"].items()
        ],
    )
    supported = d["eligible_ALS"]
    add(
        f"ALS смог построить вектор для {supported['requests']:,} запросов. Только на них Recall@100 составил {pct(supported['ALS']['recall'])} против {pct(supported['B2']['recall'])} у B2. При отсутствии пригодной истории в колонке ALS показан резерв B2. В гибриде у такого ALS нет голоса. Все сегменты описательные, длина истории сама по себе не доказывает пользу персонализации.\n"
    )
    add("## Пересечение попаданий\n")
    table(
        ["Список", *PRIMARY[:5], "Только он"],
        [
            [m, *base["overlap"][i], base["exclusive"][i]]
            for i, m in enumerate(PRIMARY[:5])
        ],
    )
    add(
        "В каждой ячейке — число запросов, где оба списка нашли хотя бы одну цель в сотне. Диагональ показывает все попадания каждого списка, последний столбец — попадания, отсутствующие у остальных четырёх. Учитываются резерв и добор. Для оценки вклада в RRF ниже отдельно отключаем источник.\n"
    )
    add("## Вклад источников\n")
    table(
        ["Сравнение", "Δ Recall@100 и 95% ДИ", "Δ NDCG@10 и 95% ДИ"],
        [[a + " − " + b, ci(a, b), ci(a, b, "ndcg")] for a, b in CONTRASTS],
    )
    add(
        f"Объединение собственных списков до ограничения в 100 позиций даёт Recall {pct(base['union'])}. После RRF и добора из глобальной популярности — {pct(base['H']['recall'])}. Набор до сокращения может содержать до 500 товаров. H12 объединяет B1 и B2. H-noX означает исключение источника X при том же алгоритме. Интервалы получены парным bootstrap по посетителям, 2 000 повторов, seed 42. Они не учитывают вариацию обучения и общие временные шоки. Поправки за множество сравнений нет.\n"
    )
    add("## Устойчивость Recall@100\n")
    table(
        ["Неделя", "Запросы", *PRIMARY],
        [
            [j + 1, w["requests"], *[pct(w[m]["recall"]) for m in PRIMARY]]
            for j, w in enumerate(weeks)
        ],
    )
    add("## Стоимость расчёта на CPU\n")
    table(
        [
            "Неделя",
            "Примеры TT",
            "BM25, с",
            "ALS, с",
            "TT, с",
            "FAISS ALS / TT, с",
            "Пик RSS, МиБ",
        ],
        [
            [
                i + 1,
                p["examples"],
                p["knn"],
                p["als"],
                p["tt"],
                " / ".join(f"{v:.2f}" for v in p["search_seconds"]),
                round(p["peak_mib"]),
            ]
            for i, w in enumerate(weeks)
            for p in [w["profile"]]
        ],
    )
    add(
        "Измерено по одному прогону каждой недели. BM25 включает сборку матрицы и соседей, ALS — обучение и восстановление профилей, TT — подготовку примеров, обучение и кодирование. Время FAISS включает сборку дневных индексов и пакетный поиск. Пик относится к процессу всей недели. Замеры не оценивают задержку API.\n"
    )
    add("## Условия эксперимента\n")
    add(
        "- В полночь UTC обновляются известные товары и последний статус наличия. Нулевой статус исключается, неизвестный разрешён. Основные признаки и модели обновляются раз в неделю. Категория текущей карточки может быть известна до первого просмотра. История содержит до 12 последних просмотров строго до запроса. Для одновременных прошлых просмотров порядок задаёт ID."
    )
    add(
        "- Item-KNN использует произведение матрицы BM25 на её транспонированную версию. Документы — товары, термы — посетители. k₁ = 1,2, b = 0,75. Для BM25 и ALS берутся последние 50 просмотров до недельной границы у посетителей с двумя и более различными товарами в этом окне."
    )
    add(
        "- Implicit ALS обучает 32 фактора за 8 итераций с α = 10 и λ = 0,1. При запросе решается задача наименьших квадратов по уникальным товарам истории и текущей карточке. Нужен хотя бы один обученный фактор прошлого товара."
    )
    add(
        "- Two-Tower на CPU использует общее представление товара и категории, отдельные MLP запроса и товара, среднее по истории и нормированные 32-мерные векторы. Обучение на завершённых переходах с отступом 30 минут. Три эпохи, батч 512, температура 0,08. Совпадающие цели и другие положительные товары того же запроса маскируются среди отрицательных примеров. Индекс TT ограничен целями обучения. Это сужает охват новых товаров."
    )
    add(
        "- FAISS IndexFlatIP выполняет точный поиск по допустимым товарам с обученными векторами. Текущий товар исключается. RRF суммирует 1/(60 + ранг) по источникам, равенства разрешаются по ID. В H входят списки категории, переходов, BM25, ALS и TT без повторного голосования глобального добора. Недостающие позиции заполняются B0."
    )
    add(
        "- Один запуск обучения на неделю с seed 42. Результаты относятся к прогнозу следующего просмотра, не измеряют влияние на продажи. [Полные агрегаты](retrieval.json)."
    )
    (REPORT / "retrieval.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    render(compute())
