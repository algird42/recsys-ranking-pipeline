# Воспроизведение · Reproduction guide

Run commands sequentially from the repository root. The first block uses only synthetic data and tracked aggregates. The full workflow requires the original RetailRocket files. Use a separate working copy for retraining to preserve the published evidence.

## Проверка без выгрузки RetailRocket

Нужны Linux, Python 3.13, uv и Make. Команды запускаются из корня проекта.

```bash
make setup test demo
make serving-report final-report
.venv/bin/python docs/figures.py
git diff --exit-code reports/serving.md reports/final.md reports/final.svg docs/assets
```

Демо обучает небольшие модели на синтетических группах. Отчёты и графики используют агрегаты из Git. Для запуска HTTP-сервиса и смены релиза см. [руководство](serving.md). [Проверки CI](../.github/workflows/audit.yml) также собирают Docker-образ и запускают обе модели.

## Полная разработка

Дополнительно нужны curl, GNU sort и место под локальные данные. Для одних матриц рекомендуется минимум 12 ГиБ. Используйте отдельную рабочую копию, поскольку команды пересобирают локальные витрины и отчёты.

```bash
make setup
make download
make audit
make verify
make baseline
make retrieval
make rank
```

Если архив RetailRocket и метаданные уже есть в `data/raw/`, пропустите загрузку. [Хеши источников](../reports/source.json) привязаны к версии 2.

| Команда | Результат |
|---|---|
| `make audit` | Встроенный ClickHouse через chDB пересоздаёт rr.events, rr.categories, rr.properties и rr.sessions в data/chdb. Витрины аудита содержат контрольные поля целей, их нельзя подавать в признаки |
| `make verify` | Независимый проход по CSV через GNU sort и Python сверяет сессии для 24 сочетаний недели и сегмента |
| `make baseline` | B0–B2, каталоги, переходы и четыре сценария наличия |
| `make retrieval` | Недельные генераторы и архив списков кандидатов. Повторный отчёт через `make retrieval-report` |
| `make ltr-features` | Четыре ранние недели и шесть недель разработки с проверкой архивных сотен |
| `make ltr-fit` | Пять моделей, подбор числа деревьев на прошлом и локальный замер задержки |
| `make ltr-sensitivity` | Повторы с разными seed и отключение компонентов |
| `make ltr-report` | Парные интервалы и график из локальных оценок |

Команда `make rank` вызывает четыре команды ltr по порядку. Для сборки только Markdown и SVG из отслеживаемых агрегатов разработки используйте `PYTHONPATH=src .venv/bin/python -m recsys.ltr_report`.

## Финальное окно и сервис

[Инструкция к финальному эксперименту](final.md) разделяет три операции. `make final-report` собирает отчёт из опубликованных чисел. `make final-verify` проверяет исходный архив при наличии локальных артефактов и истории Git. Для новой симуляции с подготовленными входами используйте `make lock`, `make replay` и `make replay-verify` в чистой рабочей копии. Новый локальный манифест не перезаписывает опубликованный. После переобучения отдельные файлы могут измениться. Сохраните результаты разработки отдельно от исходного архива.

Для сервиса на данных разработки после обучения используйте `make release`, `make serving-replay`, `make serve RANKER=X`. Нагрузочный тест `make benchmark` требует Linux и восемь доступных физических ядер. Он обновляет локальный отчёт HTTP, чей исходный хеш входит в финальный манифест. Выполняйте его отдельно от проверки оригинального результата.

Дополнительный серверный режим ClickHouse запускается командой `docker compose up -d` с переменной CLICKHOUSE_PASSWORD. HTTP привязан к 127.0.0.1:18123. Контейнер использует отдельный том, автоматического переноса данных из chDB нет.
