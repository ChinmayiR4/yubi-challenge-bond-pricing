IMAGE := yubi-bondengine:1.0.0
PY ?= python3
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run run-local test bench clean

## One command: build the pinned image and run everything end to end on the sample data.
run:
	docker build -t $(IMAGE) .
	mkdir -p out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

## Same pipeline without Docker (needs Python 3.13 + requirements.lock installed).
run-local:
	PY=$(PY) sh run.sh

test:
	$(PY) -m pytest -q

## Full benchmark: p50/p95/p99 latency, 1k / 100k / 1M batch throughput, solver stats.
bench:
	mkdir -p out
	$(PY) bench/run_bench.py --output out/bench_full.json

clean:
	rm -rf out .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
