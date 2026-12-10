#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

python3 scripts/build_native.py
python3 -m unittest discover -s tests -v
python3 acceptance.py --profile "${ACCEPTANCE_PROFILE:-full}" --output artifacts/acceptance-report.json
