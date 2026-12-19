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
