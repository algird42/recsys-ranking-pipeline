import json
from pathlib import Path


def render(s):
    md = []
    add = md.append

    def fmt(x):
        return f"{x:,}".replace(",", " ")

    def summary(rows):
        return [
            sum(r[k] for r in rows)
            for k in ("total", "purged", "ambiguous", "valid", "continued", "multi")
        ]

    def row(title, rows):
        counts = summary(rows)
        pct = counts[4] / counts[3] if counts[3] else 0
        add("| " + " | ".join([title, *map(fmt, counts), f"{pct:.2%}"]) + " |")

    all_rows = s["funnel"]
    _total, _, _, valid, continued, _ = summary(all_rows)
    cold = summary([r for r in all_rows if r["segment"] == "0"])
    add("# RetailRocket · аудит данных до обучения\n")
    add(
        f"Из {fmt(valid)} пригодных запросов на трёх окнах разработки следующий отличный от текущего товар известен для **{fmt(continued)} ({continued / valid:.2%})**. У {cold[3] / valid:.2%} запросов нет предшествующих просмотров. На долю таких запросов приходится {cold[4] / continued:.2%} всех случаев с известной целью.\n"
    )
    add(
        "Эта доля определяет, насколько общая оценка зависит от холодного старта. Сравнение с моделью переходов B2 нужно показывать отдельно для посетителей с историей. Отсутствие продолжения не означает отрицательную реакцию на рекомендации.\n"
    )
    add("## Источник и границы исследования\n")
    add(
        f"[RetailRocket на Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), версия 2, CC BY-NC-SA 4.0. [Хеши и поля](source.json). В исходном журнале {fmt(s['source_rows'])} строк. Границы — {s['first']} и {s['last']}. Время UTC. Последние неполные сутки отброшены, первые неполные сутки используются только для прогрева.\n"
    )
    add(
        f"В локальную БД загружены события и свойства строго до {s['holdout'][:10]}. Последние 28 полных суток [{s['holdout'][:10]}, {s['end'][:10]}) зарезервированы. Для полного журнала проверены только технические границы и объём. Сырые CSV содержат весь период. Изоляция действует на уровне витрин.\n"
    )
    o = s["overall"]
    add(
        f"## История до финальной выборки\n\nClickHouse {s['version']} · {fmt(o['n'])} событий · {fmt(o['visitors'])} посетителей · {fmt(o['items'])} товаров.\n"
    )
    add(
        "| Событие | Строк | Посетителей | Товаров | Несогласованный transactionid |\n|---|---:|---:|---:|---:|"
    )
    for r in s["events"]:
        add(
            f"| {r['event']} | {fmt(r['n'])} | {fmt(r['visitors'])} | {fmt(r['items'])} | {fmt(r['invalid_tx'])} |"
        )
    c = s["categories"]
    add(
        f"\nПовторных строк сверх первой копии — {fmt(s['duplicates'])}. Для сессий одинаковые товары в одну миллисекунду учитываются один раз. В дереве {c['nodes']} уникальных узлов на {c['n']} строк, корней {c['roots']}, ссылок на отсутствующего родителя {c['orphans']}.\n"
    )
    for r in s["properties"]:
        add(
            f"- {r['property']} — {fmt(r['records'])} записей, {fmt(r['items'])} товаров, конфликтов значений на одну временную метку — {r['conflicts']}."
        )
    cat = s["catalog"]
    add(
        f"\nНа {cat['as_of'][:10]} в каталоге {fmt(cat['rows'])} ранее просмотренных товаров, без известной категории — {fmt(cat['no_category'])}. Статусы наличия по последнему известному значению до среза — "
        + ", ".join(
            f"{k or 'неизвестно'} — {fmt(v)}" for k, v in cat["availability"].items()
        )
        + "."
    )
    add("\n## Воронка разработки\n")
    add(
        "Одна строка на сессию с просмотром. Пауза ≥30 минут начинает новую сессию. Цель — первый просмотр другого товара в той же сессии за следующие 30 минут. Сначала исключаются последние 30 минут каждого фолда, затем запросы с несколькими разными товарами на старте. Одновременные цели входят в число продолжений. Доля рассчитана среди пригодных запросов.\n"
    )
    add(
        "| История или период | Сессии | Граница | Неоднозначный старт | Пригодны | Продолжение | Несколько целей | Доля |\n|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    for seg in ("0", "1–5", "6–20", "21+"):
        row(seg, [r for r in all_rows if r["segment"] == seg])
    row("Всего", all_rows)
    for i in range(3):
        a, b = s["snapshots"][2 * i : 2 * i + 2]
        row(
            f"[{a['start'][:10]}, {b['stop'][:10]})",
            [r for r in all_rows if (r["week"] - 1) // 2 == i],
        )
    add(
        "\n[Недельные агрегаты, схемы и контрольные суммы](audit.json). В Parquet со статистикой сессий есть число целей для аудита. Эти файлы нельзя использовать как матрицу признаков. Сведения о наличии и категории пока проверены отдельно, проверка доступности цели и качества B0–B2 относится к следующему этапу.\n"
    )
    Path("reports/data_audit.md").write_text("\n".join(md))


if __name__ == "__main__":
    render(json.loads(Path("reports/audit.json").read_text()))
