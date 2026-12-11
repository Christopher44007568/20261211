#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

make all
./build/test_el
python3 tests/acceptance.py

echo "All UID5-0064 checks passed."
