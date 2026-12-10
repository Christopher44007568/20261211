#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p artifacts
python3 acceptance.py "$@" 2>&1 | tee artifacts/acceptance-run.log
