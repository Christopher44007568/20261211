#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 -m compileall -q batch_ot tests acceptance.py run_all_tests.py
python3 -m pytest -q tests
python3 acceptance.py
