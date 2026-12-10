#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p artifacts

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# The execution profile may isolate HOME to a relay directory while the
# scientific Python stack is installed in the real user site-packages.
if ! python3 -c 'import numpy' >/dev/null 2>&1; then
  for site_packages in \
    "/home/hj/.local/lib/python3.12/site-packages" \
    "$HOME/.local/lib/python3.12/site-packages" \
    "/usr/local/lib/python3.12/dist-packages" \
    "/usr/lib/python3/dist-packages"; do
    if [ -d "$site_packages/numpy" ]; then
      export PYTHONPATH="$site_packages:$PYTHONPATH"
      break
    fi
  done
fi

python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unit-test.log
python3 -m tensor_relay.acceptance 2>&1 | tee artifacts/acceptance.log

python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("artifacts/acceptance-report.json").read_text())
if not report["all_pass"]:
    raise SystemExit(f"acceptance gates failed: {report['gates']}")
print("FINAL ACCEPTANCE:", json.dumps(report["gates"], sort_keys=True))
PY
