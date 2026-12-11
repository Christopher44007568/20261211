#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p artifacts/logs

make all
./build/test_robust | tee artifacts/logs/unit-tests.log
python3 scripts/acceptance.py
