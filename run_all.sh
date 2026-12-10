#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
./scripts/build_native.sh
./run_tests.sh
python3 acceptance.py
