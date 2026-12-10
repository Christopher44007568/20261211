#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! python3 -c 'import torch' >/dev/null 2>&1; then
  for site_dir in "$HOME/.local/lib/python3.12/site-packages" \
                   /home/hj/.local/lib/python3.12/site-packages; do
    if [[ -d "$site_dir" ]]; then
      export PYTHONPATH="$site_dir${PYTHONPATH:+:$PYTHONPATH}"
      break
    fi
  done
fi

./run_tests.sh
./run_acceptance.sh
python3 -m gradient_penalty.benchmark --check \
  --output artifacts/benchmark-report.json
