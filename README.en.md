# Next-item recommendations after the first product view

[Русский](README.md) · **English**　 |　 [Model card](docs/model-card.md) · [Interview brief (RU)](docs/interview.md) · [Résumé bullets](docs/resume.md)

Which ten products should appear on the first product page of a session? On RetailRocket, 70% of queries with an observed next item had no prior visitor history. **Hybrid retrieval with LightGBM RankXENDCG** improved NDCG@10 from **0.15329 to 0.23657** over item transitions (B2).

| Final 28 days | Paired 95% CI for the gain | HTTP p95 with 8 clients |
|---|---|---|
| **+0.08328** NDCG@10 (+54.33%) | **[+0.08103, +0.08577]** | **60.37 ms** on a development snapshot |

The system met [all four criteria for a controlled A/B test](reports/final.md). The effect on carts and sales remains unknown. [Experiment design (RU)](docs/interview.md#online)

## Architecture

![Training, release and request handling](docs/assets/architecture.en.svg)

Embedded ClickHouse (chDB) reconstructs sessions across day boundaries. Polars builds historical snapshots. FastAPI serves requests from memory without querying the analytical database.

1. Five sources retrieve candidates from category popularity (B1), item transitions (B2), BM25 item neighbours, implicit ALS and a PyTorch two-tower model. FAISS handles vector search for the last two.
2. Reciprocal Rank Fusion combines source positions. Eligibility filters and popularity backfill produce 100 candidates. RankXENDCG reranks them and returns up to ten items.
3. Visitors without a stored profile skip ALS. On ranker failure the service keeps the hybrid order. Index failures route to item transitions or global popularity. [API and monitoring guide (RU)](docs/serving.md)

## Quick start without RetailRocket

Run from the repository root on Linux with Python 3.13, uv and Make.

```bash
make setup test
make demo
make final-report
```

The synthetic demo exercises healthy serving, ranker and index failures, and recovery. The last command rebuilds the [actual holdout report](reports/final.md) from committed aggregates.

To try the HTTP API with Docker Compose, start the stack and wait for readiness.

```bash
docker compose -f compose.api.yaml --profile monitoring up -d --build --wait
curl -fsS http://127.0.0.1:18080/v1/recommend \
  --json '{"itemid":1,"visitorid":7,"timestamp":100,"k":3}'
docker compose -f compose.api.yaml --profile monitoring down
```

Visit [Swagger UI](http://127.0.0.1:18080/docs) and [Prometheus](http://127.0.0.1:19090) before stopping the stack. Timestamps are Unix milliseconds. The demo snapshot starts at zero.

## Evaluation

The [protocol](configs/final.toml) and [input hashes](reports/final_lock.json) were frozen before scoring. The replay covered 21 August through 17 September 2015 UTC with weekly retraining on past data and daily catalog updates. The target was the first different item viewed within 30 minutes in the same session.

Of 326,950 queries, 45,456 had a continuation. The first three metrics use those queries. Confidence intervals use 2,000 paired bootstrap draws clustered by visitor.

| Metric | B2 | Hybrid + X |
|---|---:|---:|
| NDCG@10 | 0.15329 | **0.23657** |
| HR@10 | 20.88% | **36.25%** |
| Recall@100 | 23.62% | **55.93%** |
| Hits per 1,000 queries including sessions without a continuation | 29.03 | **50.40** |

### Where the system loses targets

![Mutually exclusive outcomes for target items](docs/assets/targets.en.svg)

Simultaneous views can produce several targets per query. Catalog restrictions excluded 19.34% of targets. Those items still count in the denominator. Even a perfect reranking of the B2 candidates would reach only 0.23618 NDCG@10.

### Gains by visitor history

![Paired intervals by prior view count](docs/assets/segments.en.svg)

The gain was +0.07674 with zero observed history. Visitors with 6–20 previous views had the largest point estimate. These segments are descriptive. All visitors received the same policy.

### Why RankXENDCG

![Five rankers on the development windows](docs/assets/tradeoff.en.svg)

On [three development windows](reports/ltr.md), LambdaRank led RankXENDCG by 0.00125 NDCG@10. The selection rule favoured lower p95 for gaps below 0.002. RankXENDCG had the lower p95. In a [separate HTTP benchmark](reports/serving.md), the gap at eight clients was just 0.01 ms, too small to establish a reliable speed advantage.

## Reproduction and evidence

[Data audit](reports/data_audit.md) · [Baselines](reports/baseline.md) · [Retrieval](reports/retrieval.md) · [Learning to rank](reports/ltr.md) · [Final aggregates](reports/final.json) · [Full workflow](docs/reproduce.md). Detailed research reports are in Russian.

Data from [RetailRocket, version 2](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), CC BY-NC-SA 4.0. Git tracks code and aggregate results. Raw events, visitor profiles, trained models and individual predictions stay local.

## Code and data rights

The author retains rights to the code. No open-source license is granted for the code. CC BY-NC-SA 4.0 applies to the original RetailRocket dataset.
