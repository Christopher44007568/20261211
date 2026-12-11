#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p artifacts
python3 -m asymmetric_bayes.benchmark \
  --check --n "${BENCH_N:-5000000}" --reps "${BENCH_REPS:-5}" \
  2>&1 | tee artifacts/benchmark-run.log
