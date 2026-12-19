FROM python:3.13-slim-bookworm AS dependencies
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv==0.14.0 && uv sync --frozen --only-group serving --no-install-project --no-cache

FROM python:3.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd --uid 10001 --create-home app
WORKDIR /app
ENV PYTHONPATH=/app/src PATH="/app/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 RANKER=X
COPY --from=dependencies /app/.venv /app/.venv
COPY src/recsys/api.py src/recsys/demo.py src/recsys/release.py src/recsys/engine.py src/recsys/evaluation.py src/recsys/online_features.py ./src/recsys/
RUN python -c "from recsys.demo import build; from pathlib import Path; build(Path('/app/demo'))" && chmod -R a+rX /app/demo
COPY docker-entry.py ./
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=2)"]
CMD ["python","docker-entry.py"]
