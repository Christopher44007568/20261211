#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p artifacts

echo "== clean build (C++17, warnings enabled) =="
make clean all 2>&1 | tee artifacts/build.log

echo "== C++ contract and chunk-equivalence tests =="
./build/test_bencode 2>&1 | tee artifacts/unit-test.log

echo "== independent Python differential acceptance and performance gate =="
python3 tools/acceptance.py 2>&1 | tee artifacts/acceptance-run.log

echo "ALL CHECKS PASSED"
