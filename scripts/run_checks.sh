#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

bash scripts/build_native.sh
python3 -m compileall -q sparse_embedding_bag bench tests acceptance.py run_all_tests.py
python3 run_all_tests.py

if [[ "${RUN_BENCH:-0}" == "1" ]]; then
  python3 bench/benchmark.py
fi

python3 -u acceptance.py
