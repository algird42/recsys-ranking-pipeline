UV := $(if $(wildcard .tools/bin/uv),.tools/bin/uv,uv)
export POLARS_MAX_THREADS := 4
export PYTHONPATH := src
setup:
	$(UV) sync --frozen
download:
	mkdir -p data/raw
	curl -fsSL --retry 3 https://www.kaggle.com/api/v1/datasets/view/retailrocket/ecommerce-dataset -o data/raw/meta.json
	curl -fsSL --retry 3 https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset -o data/raw/retailrocket.zip.tmp
	mv data/raw/retailrocket.zip.tmp data/raw/retailrocket.zip
audit:
	.venv/bin/python -u -m recsys.audit
test:
	.venv/bin/python -m pytest -q
verify:
	.venv/bin/python -m recsys.reference
	.venv/bin/python -c 'import json; assert json.load(open("data/reference.json")) == json.load(open("reports/audit.json"))["funnel"]; print("Reference matches all weeks and segments")'

.PHONY: baseline
baseline:
	.venv/bin/python -m recsys.slices
	.venv/bin/python -u -m recsys.baseline
	OPENBLAS_NUM_THREADS=1 .venv/bin/python -m recsys.compare
	.venv/bin/python -m recsys.availability
	.venv/bin/python -m recsys.summary

.PHONY: retrieval retrieval-report
retrieval:
	.venv/bin/python -m recsys.history
	@set -e; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; \
	for week in 0 1 2 3 4 5; do .venv/bin/python -m recsys.retrieve $$week; done
	$(MAKE) retrieval-report

retrieval-report:
	OPENBLAS_NUM_THREADS=1 .venv/bin/python -m recsys.retrieval_report
.PHONY: rank ltr-study ltr-features ltr-fit ltr-report
rank: ltr-study
ltr-study:
	$(MAKE) ltr-features
	$(MAKE) ltr-fit
	$(MAKE) ltr-sensitivity
	$(MAKE) ltr-report
ltr-features:
	.venv/bin/python -m recsys.ltr_features earlier
	@set -e; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; \
	for w in -4 -3 -2 -1 0 1 2 3 4 5; do \
	.venv/bin/python -u -m recsys.ltr_features $$w; \
	.venv/bin/python -m recsys.ltr build $$w; done
ltr-fit:
	@set -e; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; \
	for f in 0 1 2; do for m in L P1 X C P0; do \
	.venv/bin/python -u -m recsys.ltr $$f $$m; done; done
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m recsys.ltr_latency
ltr-report:
	OPENBLAS_NUM_THREADS=1 .venv/bin/python -m recsys.ltr_analysis
	.venv/bin/python -m recsys.ltr_report

.PHONY: ltr-sensitivity
ltr-sensitivity:
	@set -e; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; \
	for w in -4 -3 -2 -1 0 1 2 3 4 5; do .venv/bin/python -m recsys.ltr_ablation build $$w; done; \
	for f in 0 1 2; do for m in noTT context; do .venv/bin/python -m recsys.ltr_ablation $$f $$m; done; done; \
	.venv/bin/python -m recsys.ltr_seed

RANKER ?= X
.PHONY: demo release serve benchmark serving-replay serving-report
demo release serve benchmark serving-replay: export OPENBLAS_NUM_THREADS := 1
demo release serve benchmark serving-replay: export MKL_NUM_THREADS := 1
demo release serve benchmark serving-replay: export OMP_NUM_THREADS := 1
demo:
	.venv/bin/python -m recsys.demo
release:
	.venv/bin/python -m recsys.release
serve:
	RELEASE_DIR=artifacts/releases/$$(cat artifacts/current) RANKER=$(RANKER) .venv/bin/python -m uvicorn recsys.api:create --factory --host 127.0.0.1 --port 8000 --no-access-log
benchmark:
	.venv/bin/python -m recsys.loadtest
serving-replay:
	.venv/bin/python -m recsys.replay
serving-report:
	.venv/bin/python -m recsys.serving_report

.PHONY: lock replay final-report
lock replay final-report: export OPENBLAS_NUM_THREADS := 1
lock replay final-report: export MKL_NUM_THREADS := 1
lock replay final-report: export OMP_NUM_THREADS := 4
lock:
	.venv/bin/python -m recsys.final_run lock
replay:
	.venv/bin/python -u -m recsys.final_run replay
final-report:
	.venv/bin/python -m recsys.final_report

.PHONY: final-verify
final-verify:
	OPENBLAS_NUM_THREADS=1 .venv/bin/python -m recsys.final_report verify

.PHONY: replay-verify
replay-verify:
	OPENBLAS_NUM_THREADS=1 .venv/bin/python -m recsys.final_report replay-verify
