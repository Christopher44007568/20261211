#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p artifacts

echo "== Unit and UID 5-0063 contract tests =="
python3 -m unittest discover -s tests -v

echo "== End-to-end lifecycle demo =="
python3 examples/demo_recovery.py

echo "== Time, accuracy and memory gate =="
export BENCH_MEMBERS="${BENCH_MEMBERS:-16}"
export BENCH_NUMEL="${BENCH_NUMEL:-200000}"
export BENCH_RUNS="${BENCH_RUNS:-1}"
python3 benchmarks/bench_recovery.py \
    --members "$BENCH_MEMBERS" \
    --numel "$BENCH_NUMEL" \
    --runs "$BENCH_RUNS" \
    --deadline 10 | tee artifacts/benchmark-check.json

echo "ALL CHECKS PASSED"
