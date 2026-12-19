# Формулировки для резюме

[Отчёт](../reports/final.md) · [Нагрузочный тест](../reports/serving.md) · [Разбор для интервью](interview.md)

Выберите один блок под вакансию. Для hh.ru подойдёт короткая версия, для проектного раздела резюме — два или три пункта из профильного блока.

## Короткая версия

**RetailRocket · Рекомендательная система для интернет-магазина**
Построил двухэтапную систему рекомендаций на 2,76 млн событий. На отложенных 28 днях повысил NDCG@10 с 0,1533 до 0,2366 (+54,3%) относительно переходов между товарами. Реализовал FastAPI-сервис с p95 60,4 мс при восьми клиентах на локальном стенде со снимком разработки.

## Data Scientist · ранжирование и эксперименты

- Подготовил в ClickHouse и Polars исторические срезы RetailRocket. Сравнил пять ранжировщиков на одинаковых кандидатах для 78 810 запросов с продолжением.
- Объединил пять источников кандидатов и применил LightGBM RankXENDCG. На финальных 28 днях увеличил Recall@100 с 23,62% до 55,93% и NDCG@10 с 0,15329 до 0,23657 относительно модели переходов.
- Оценил прирост NDCG@10 на 45 456 запросах с продолжением с помощью парного bootstrap по посетителям. Получил 95% ДИ [+0,08103, +0,08577] и подготовил дизайн A/B-теста.

**Стек** · Python, SQL, ClickHouse, Polars, LightGBM, CatBoost, PyTorch, implicit, FAISS.

## ML Engineer · поиск и сервис

- Реализовал гибридный поиск на основе переходов, популярности в категории, Item-KNN/BM25, ALS и Two-Tower. Объединил кандидатов через RRF и ранжировал топ-100 с помощью LightGBM.
- Разработал FastAPI-сервис с версионированием снимков, проверкой совместимости артефактов и резервными стратегиями. Настроил Docker Compose, Prometheus и GitHub Actions.
- На снимке разработки провёл локальный нагрузочный тест двух ранжировщиков на 238 714 HTTP-запросах к известным товарам. Для RankXENDCG при восьми клиентах получил 175,4 запроса/с и p95 60,37 мс.

**Стек** · Python, FastAPI, Docker, Prometheus, GitHub Actions, FAISS, PyTorch, LightGBM, ClickHouse.

## English · selected project

**RetailRocket | Two-stage product recommendations**

- Built a five-source retrieval pipeline and a LightGBM RankXENDCG reranker. Improved NDCG@10 from 0.1533 to 0.2366 over item transitions on a 28-day temporal holdout.
- Estimated a paired 95% confidence interval of [+0.0810, +0.0858] for the NDCG@10 gain across 45,456 queries with a continuation, resampling by visitor.
- Implemented versioned FastAPI inference, fallback routing and Prometheus monitoring. Measured 175.4 requests/s at 60.37 ms p95 with eight concurrent clients in a local HTTP benchmark on a development snapshot.

## Как представить проект

Укажите раздел «Личные проекты». Рост 54,3% относится к офлайн-метрике всей системы. HTTP-тест проводился локально. Онлайн-эксперимент спроектирован, данных о влиянии на продажи нет. Ссылка на приватный репозиторий доступна только читателям с правами доступа.
