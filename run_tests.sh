#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p artifacts
python3 -m compileall -q state_transitions tests
python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unittest.log
