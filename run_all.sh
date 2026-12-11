#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR/python${PYTHONPATH:+:$PYTHONPATH}"

make clean
make test
python3 scripts/acceptance.py
python3 benchmarks/benchmark_batch.py \
  --points 300000 --degree 16 --repeats 7 \
  --output reports/benchmark-report.json
python3 benchmarks/memory_gate.py \
  --points 8000000 --degree 32 \
  --output reports/memory-report.json

make bench
./build/bench_scalar --points 2000000 --degree 16 --iterations 7 \
  --output reports/native-benchmark-report.json

cp reports/acceptance-report.json artifacts/acceptance-report.json 2>/dev/null || true
cp reports/benchmark-report.json artifacts/benchmark-report.json 2>/dev/null || true
cp reports/memory-report.json artifacts/memory-report.json 2>/dev/null || true
cp reports/native-benchmark-report.json artifacts/native-benchmark-report.json 2>/dev/null || true

echo "All scalar_batch verification gates passed."
