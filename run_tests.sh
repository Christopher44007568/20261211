#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

mkdir -p artifacts build
export PATH="/home/hj/.local/bin:${PATH}"

echo "== clean and build =="
make clean
make all 2>&1 | tee artifacts/build.log

echo "== C11 regression tests =="
./build/flacmeta_tests 2>&1 | tee artifacts/test.log

echo "== AddressSanitizer and UndefinedBehaviorSanitizer =="
make build-asan 2>&1 | tee artifacts/asan-build.log
./build/flacmeta_tests_asan 2>&1 | tee artifacts/asan.log

echo "== Python end-to-end acceptance =="
python3 tests/acceptance.py 2>&1 | tee artifacts/acceptance.log

echo "== performance and state gate =="
./build/flacmeta bench \
  --bytes 67108864 \
  --chunk-size 65536 \
  --rounds 5 \
  --warmup 1 \
  --gate-mbps 300 \
  --report artifacts/benchmark-report.json 2>&1 | tee artifacts/benchmark.log

python3 - <<'PY'
import json
from pathlib import Path

root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
report = json.loads((root / "artifacts" / "benchmark-report.json").read_text())
acceptance = json.loads((root / "artifacts" / "acceptance-report.json").read_text())
if not report.get("passed"):
    raise SystemExit("benchmark gate failed")
if not acceptance.get("ok"):
    raise SystemExit("acceptance checks failed")
print(
    "FINAL_GATE_OK",
    f"median_mbps={report['throughput_mbps_decimal']['median']:.3f}",
    f"state_bytes={report['parser_state_bytes']}",
    f"acceptance_checks={acceptance['check_count']}",
)
PY

echo "All flacmeta verification stages passed."
