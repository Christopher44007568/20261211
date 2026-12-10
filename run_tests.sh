#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

mkdir -p artifacts build
LOG_FILE="$ROOT/artifacts/run-tests.log"
exec > >(tee "$LOG_FILE") 2>&1

echo "==> Clean build with C++17"
make clean
make all

echo "==> Running C++ unit and arbitrary-cut equivalence tests"
./build/smiles_tests

echo "==> Running Python CLI acceptance tests"
python3 tests/acceptance.py

echo "==> Building and running ASan/UBSan tests"
make asan

echo "==> Running 100 MB/s and 64 KiB active-state benchmark gate"
./build/smiles_cli bench \
    --bytes 120000000 \
    --rounds 7 \
    --chunk-size 65536 \
    --gate-mbps 100 \
    --state-limit 65536 \
    --output artifacts/benchmark-report.json

python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("artifacts/benchmark-report.json").read_text(encoding="utf-8"))
if not report.get("ok"):
    raise SystemExit(f"benchmark gate failed: {report}")
if report["median_mb_per_second"] < 100.0:
    raise SystemExit(
        f"median throughput {report['median_mb_per_second']:.2f} MB/s "
        "is below 100 MB/s"
    )
if report["parser_state_bytes"] >= 64 * 1024:
    raise SystemExit(
        f"parser state {report['parser_state_bytes']} bytes exceeds 64 KiB"
    )
print(
    "benchmark gate passed: "
    f"median={report['median_mb_per_second']:.2f} MB/s, "
    f"best={report['best_mb_per_second']:.2f} MB/s, "
    f"state={report['parser_state_bytes']} bytes"
)
PY

echo "==> All SMILES stream checks passed"
