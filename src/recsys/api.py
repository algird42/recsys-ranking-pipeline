"""Stateless HTTP surface; one CPU inference at a time per worker."""

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from recsys.engine import EmptyCatalog, Engine


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Event(Strict):
    timestamp: int = Field(ge=0)
    itemid: int = Field(ge=0, lt=2**31)


class Query(Event):
    visitorid: int | None = Field(default=None, ge=0, lt=2**31)
    history: list[Event] = Field(default_factory=list, max_length=1000)
    history_count: int | None = Field(
        default=None,
        ge=0,
        lt=2**31,
        description="Total distinct (timestamp,itemid) views today before this request. When truncated, send at least the latest 12 distinct views.",
    )
    k: int = Field(default=10, ge=1, le=10)


class Item(BaseModel):
    itemid: int
    sources: list[str]


class Result(BaseModel):
    release: str
    model: str
    catalog_ms: int
    mode: str
    reason: str | None
    als_active: bool
    items: list[Item]


def create(engine=None):
    if engine is None:
        engine = Engine(Path(os.environ["RELEASE_DIR"]), os.getenv("RANKER", "X"))
    app = FastAPI(title="RetailRocket · Recommendations", version="1.0")
    registry = CollectorRegistry()
    labels = dict(registry=registry)
    requests = Counter("rec_requests", "HTTP requests", ["status"], **labels)
    route = Counter("rec_route", "Recommendations", ["mode", "reason"], **labels)
    elapsed = Histogram(
        "rec_seconds",
        "Time inside ASGI request handler",
        buckets=[0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1],
        **labels,
    )
    age = Gauge("rec_catalog_age_seconds", "Wall clock minus snapshot", **labels)
    missing = Counter("rec_missing_category", "No anchor category", **labels)
    cold = Counter("rec_als_inactive", "Ranked requests without ALS", **labels)
    coverage = Gauge(
        "rec_coverage", "Distinct emitted items / eligible pool since startup", **labels
    )
    info = Gauge("rec_release", "Loaded snapshot", ["release", "ranker"], **labels)
    info.labels(engine.release, engine.key).set(1)
    shown = set()

    @app.middleware("http")
    async def observe(request, call_next):
        if request.url.path != "/v1/recommend":
            return await call_next(request)
        code = 500
        with elapsed.time():
            try:
                response = await call_next(request)
                code = response.status_code
                return response
            finally:
                requests.labels(str(code)).inc()

    @app.get("/live")
    async def live():
        return {"live": True}

    @app.get("/ready")
    async def ready():
        if not engine.pool:
            raise HTTPException(503, "empty catalog")
        return dict(
            release=engine.release,
            model=engine.key,
            demo=engine.meta["demo"],
            snapshot_ms=engine.day,
            index_bytes=sum(idx.ntotal * idx.d * 4 for _, idx in engine.index.values()),
            catalog=len(engine.pool),
        )

    @app.get("/metrics")
    async def metrics():
        age.set(time.time() - engine.day / 1000)
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/recommend", response_model=Result)
    async def recommend(query: Query):
        if not engine.day <= query.timestamp < engine.day + 86400000:
            raise HTTPException(422, "request outside catalog day")
        if any(not engine.day <= e.timestamp < query.timestamp for e in query.history):
            raise HTTPException(
                422, "history must be within snapshot day and before request"
            )
        events = [
            i
            for _, i in sorted(
                {(e.timestamp, e.itemid) for e in query.history}, reverse=True
            )
        ]
        count = len(events) if query.history_count is None else query.history_count
        if count < len(events) or len(events) < min(12, count):
            raise HTTPException(
                422, "history_count requires the latest min(12, count) distinct views"
            )
        if query.itemid not in engine.cats:
            missing.inc()
        try:
            result = engine.recommend(
                query.itemid, query.visitorid, events[:12], query.k, history_count=count
            )
        except EmptyCatalog as exc:
            raise HTTPException(503, "no eligible recommendations") from exc
        route.labels(result["mode"], result["reason"] or "none").inc()
        if result["mode"] == "ranked" and not result["als_active"]:
            cold.inc()
        shown.update(i["itemid"] for i in result["items"])
        coverage.set(len(shown) / len(engine.pool))
        return result

    return app
