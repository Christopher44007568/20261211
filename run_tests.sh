#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CXX="${CXX:-g++}"
BUILD_DIR="build"
ARTIFACT_DIR="artifacts"
mkdir -p "$BUILD_DIR" "$ARTIFACT_DIR"
exec > >(tee "$ARTIFACT_DIR/run-tests.log") 2>&1

CXX_WARNING_FLAGS=(
    -std=c++17
    -O3
    -Wall
    -Wextra
    -Wpedantic
    -Werror
    -Iinclude
)

echo "==> Building C++ parser and unit tests"
"$CXX" "${CXX_WARNING_FLAGS[@]}" \
    src/ply_parser.cpp tests/test_ply_parser.cpp \
    -o "$BUILD_DIR/plystream_tests"
"$CXX" "${CXX_WARNING_FLAGS[@]}" \
    src/ply_parser.cpp src/ply_cli.cpp \
    -o "$BUILD_DIR/plystream"

echo "==> Running C++ parser tests"
"$BUILD_DIR/plystream_tests"

echo "==> Running Python CLI acceptance tests"
python3 tests/acceptance.py

echo "==> Running 200 MB/s streaming benchmark gate"
"$BUILD_DIR/plystream" bench \
    --generate "$BUILD_DIR/benchmark.ply" \
    --vertices 3000000 \
    --faces 6000000 \
    --runs 7 \
    --warmup 1 \
    --gate-mbps 200 \
    --report artifacts/benchmark-report.json

python3 - <<'PY'
import json
from pathlib import Path

report_path = Path("artifacts/benchmark-report.json")
report = json.loads(report_path.read_text(encoding="utf-8"))
if not report.get("ok"):
    raise SystemExit(f"benchmark gate failed: {report}")
if report["median_mb_per_second"] < 200.0:
    raise SystemExit(
        f"median throughput {report['median_mb_per_second']} MB/s is below 200 MB/s"
    )
if report["stream_state_bytes"] >= 1024 * 1024:
    raise SystemExit("stream parser state exceeded 1 MiB")
print(
    "benchmark gate passed: "
    f"median={report['median_mb_per_second']:.2f} MB/s, "
    f"best={report['best_mb_per_second']:.2f} MB/s, "
    f"state={report['stream_state_bytes']} bytes"
)
PY

echo "==> All PLY stream checks passed"
