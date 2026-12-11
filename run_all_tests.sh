#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p artifacts
python3 -m compileall -q pair_preference tests acceptance.py examples
python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unit-tests.log
python3 acceptance.py
