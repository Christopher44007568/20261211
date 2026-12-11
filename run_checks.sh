#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p artifacts

echo "== unit tests =="
python3 -m unittest discover -s tests -p 'test_*.py' -v \
  2>&1 | tee artifacts/unittest.log

echo "== differential acceptance =="
python3 acceptance.py 2>&1 | tee artifacts/acceptance-run.log

echo "== throughput gate =="
python3 -m asymmetric_bayes.benchmark \
  --check --n 5000000 --reps 5 \
  2>&1 | tee artifacts/benchmark-run.log

echo "All checks passed."
