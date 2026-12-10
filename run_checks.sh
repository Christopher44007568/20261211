#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SITE_PACKAGES="/home/hj/.local/lib/python3.12/site-packages"
if [[ -d "$SITE_PACKAGES" ]]; then
  export PYTHONPATH="$ROOT:$SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

python3 -m unittest discover -s tests -v
python3 acceptance.py
