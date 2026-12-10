#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE="/home/hj/.local/lib/python3.12/site-packages"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$SITE" ]]; then
  export PYTHONPATH="$SITE:$PYTHONPATH"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

python3 "$ROOT/blockprecond/build_native.py"
python3 -m pytest "$ROOT/tests" -q
python3 "$ROOT/acceptance.py"
