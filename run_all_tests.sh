#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p artifacts

python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unit-tests.log
python3 acceptance.py 2>&1 | tee artifacts/acceptance-run.log
python3 -m chunk_f1.cli bench \
  --tokens 1000000 \
  --chunk-size 1024 \
  --repeats 5 \
  --gate 1000000 \
  --strict \
  --output artifacts/benchmark-report.json

python3 examples/quickstart.py | tee artifacts/example.log
