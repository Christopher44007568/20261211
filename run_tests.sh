#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

make clean
make all
./build/test_ubbp
python3 tests/acceptance.py

mkdir -p artifacts
./build/ubbp-bench --blocks 2048 --chunk 65536 --runs 7 \
  --json artifacts/benchmark-report.json

python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("artifacts/benchmark-report.json").read_text(encoding="utf-8"))
summary = report["summary"]
print(
    "benchmark median "
    f"{summary['median_mb_per_s']:.2f} MB/s, "
    f"best {summary['best_mb_per_s']:.2f} MB/s, "
    f"parser state max {summary['parser_state_bytes_max']} bytes"
)
if not summary["passed"]:
    raise SystemExit("performance or memory gate failed")
PY

echo "all checks passed"
