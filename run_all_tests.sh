#!/usr/bin/env bash
set -euo pipefail

mkdir -p artifacts

python3 -m compileall -q hard_focus acceptance.py
python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unit-tests.log
python3 acceptance.py 2>&1 | tee artifacts/acceptance-run.log
