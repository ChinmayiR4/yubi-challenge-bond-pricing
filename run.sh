#!/bin/sh
# End-to-end run on the sample data: tests, pricing (both engines), elasticity, quick benchmark.
# Used as the container entrypoint and by `make run-local`.
set -eu
PY="${PY:-python}"
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0
mkdir -p out

echo "== 1/4 test suite =="
"$PY" -m pytest -q -p no:cacheprovider

echo "== 2/4 price sample bonds (reference Decimal engine and vectorized fast engine) =="
"$PY" -m bondengine price --input data/sample_bonds.csv --output out/results_reference.csv --engine reference
"$PY" -m bondengine price --input data/sample_bonds.csv --output out/results_fast.csv --engine fast
"$PY" -m bondengine price --input data/sample_bonds.json --output out/results_json.csv --engine reference

echo "== 3/4 elasticity on sample (synthetic) market observations =="
"$PY" -m bondengine elasticity --input data/sample_market.csv --output out/elasticity.json \
    --price-min 95 --price-max 105 --supply 1000

echo "== 4/4 quick benchmark (full run: make bench) =="
"$PY" bench/run_bench.py --quick --output out/bench_quick.json

echo "done: results in out/"
