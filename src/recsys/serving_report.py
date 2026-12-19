"""Reproduce the HTTP comparison from public aggregate files only."""

import json
from pathlib import Path
from statistics import median

ROOT = Path("reports")
NAMES = {"L": "LambdaRank", "X": "RankXENDCG"}


def render():
    load = json.loads((ROOT / "http_load.json").read_text())
    replay = json.loads((ROOT / "serving_replay.json").read_text())
    meta = load["arms"][0]["meta"]
    rows = []
    p95 = {}
    total = 0
    for arm in sorted(load["arms"], key=lambda a: (a["concurrency"], a["arm"])):
        key = arm["meta"]["model"]
        if not (arm["meta"]["release"] == meta["release"] == replay[key]["release"]):
            raise ValueError("Mixed serving releases")
        runs = arm["runs"]
        if not (len(runs) == 3 and arm["seconds"] == 120 and arm["warmup"] == 30):
            raise ValueError("Incomplete load benchmark")

        def mid(field):
            return median(r[field] for r in runs)

        n = sum(r["requests"] for r in runs)
        total += n
        err = sum(r["errors"] for r in runs)
        fallback = sum(r["fallback"] for r in runs)
        times = [r["p95"] for r in runs]
        if arm["concurrency"] == 8:
            p95[key] = mid("p95")
        rows.append(
            f"| {NAMES[key]} | {arm['concurrency']} | {n} | {mid('p50'):.2f} | {mid('p95'):.2f} | {min(times):.2f}–{max(times):.2f} | {mid('p99'):.2f} | {mid('ranked_rps'):.1f} | {max(r['peak_mib'] for r in runs):.1f} | {err} | {fallback / n:.2%} |"
        )
    winner = min(p95, key=p95.get)
    daily = []
    x = replay["X"]
    known = x["profiles"]["known_ranked"]
    fallback = x["modes"]["B0"]
    other = x["parity"]["different_policy"] - fallback
    for key, r in replay.items():
        p = r["parity"]
        daily.append(
            f"| {NAMES[key]} | {r['ndcg10']:.5f} | {r['hr10']:.2%} | {r['coverage']:.2%} | {sum(r['exact'].values())}/{r['requests']} | {p['aligned_exact']}/{p['aligned']} |"
        )
    return f"""# LambdaRank и RankXENDCG под нагрузкой

При восьми клиентах меньший медианный p95 показал **{NAMES[winner]}**. Разрыв составил {abs(p95["L"] - p95["X"]):.2f} мс. По [правилу выбора](../docs/implementation.ru.md) это кандидат для сравнения с B2. На [трёх окнах разработки](ltr.md) NDCG@10 выше у LambdaRank (0,22588 против 0,22462), но разница 0,00125 меньше порога 0,002. На этом этапе финальное окно ещё не использовалось. См. [результат за 28 суток](final.md).

## HTTP от отправки до чтения ответа

| Модель | Клиенты | Запросы | p50, мс | p95, мс | Размах p95 | p99, мс | RPS | RSS, МиБ | Ошибки | Резерв |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

В исходном нагрузочном тесте на снимке разработки до расширения контракта истории выполнено {total} запросов без прогрева. Для каждой конфигурации после 30 с прогрева выполнено три прогона по 120 с. В таблице медианы по прогонам, максимум VmHWM процесса и суммарные счётчики. Квантили и RPS учитывают только штатную выдачу. Порог проекта для p95 при восьми клиентах равен 100 мс.

Стенд — {load["cpu"]}, Linux, Uvicorn на хосте, HTTP/1.1 keep-alive по loopback. У каждой из четырёх одновременно работающих конфигураций одно отдельное физическое ядро сервера и одно для клиентов, один процесс API и один поток вычислений. Релиз `{meta["release"]}`, каталог из {meta["catalog"]} товаров. Два FAISS IndexFlatIP занимают {meta["index_bytes"] / 2**20:.2f} МиБ под векторы без учёта словарей и BM25.

Все клиенты циклически отправляют один набор из 100 запросов на известные товары с разными смещениями. 70 без истории, 30 с историей, seed 42. Следующий запрос отправляется после получения ответа. Такой тест измеряет локальную задержку при фиксированной параллельности. Общие ресурсы CPU, отсутствие ротации ядер и три повтора ограничивают точность сравнения. Небольшое преимущество по медиане не доказывает устойчивого превосходства. Сетевые задержки вне машины и очередь при открытом потоке здесь не измерялись.

## Проверка на событиях 14 августа 2015 года, UTC

| Модель | NDCG@10 | HR@10 | Покрытие | Точный топ-10, все | При одинаковой политике |
|---|---:|---:|---:|---:|---:|
{chr(10).join(daily)}

После расширения контракта проверены все запросы с продолжением за день разработки. Старый экспорт исключал истории длиннее 100 событий. Компактная передача последних 12 просмотров и полного дневного счётчика вернула в проверку три таких запроса. Для RankXENDCG совпали {x["exact"]["known_ranked"]} из {known} штатных ответов с сохранённым профилем. Сравнение учитывает состав и порядок десятки, а метрики включают резерв.

В {other} запросах пакетная модель использовала ALS по истории внутри дня. Сервис по контракту отключает ALS без профиля на срезе. Ещё в {fallback} случаях ({fallback / x["requests"]:.2%}) неизвестный товар получил B0. Для {x["parity"]["anonymous_checked"]} запросов с историей и неизвестным ID повтор без ID дал тот же ответ. В [финальном протоколе](../configs/final.toml) закреплены обе ветки маршрутизации API. Метрики за сутки служат диагностикой и не заменяют оценку по трём окнам.

При искусственном сбое ранжировщика для обеих моделей получен H, при сбое индекса — B2 с переходами и B0 без них. После снятия сбоя обе вернулись в ranked. Эти проверки проводились отдельно от нагрузочных прогонов.

[Все прогоны](http_load.json) · [Агрегаты сверки и отказов](serving_replay.json) · [Воспроизведение](../docs/serving.md)
"""


if __name__ == "__main__":
    (ROOT / "serving.md").write_text(render())
