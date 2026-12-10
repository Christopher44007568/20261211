#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! python3 -c 'import numpy' >/dev/null 2>&1; then
  for site_dir in /home/hj/.local/lib/python3.12/site-packages "$HOME/.local/lib/python3.12/site-packages"; do
    if [[ -d "$site_dir" ]]; then
      export PYTHONPATH="$site_dir${PYTHONPATH:+:$PYTHONPATH}"
      break
    fi
  done
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

python3 -m unittest discover -s tests -v
if python3 -m pytest --version >/dev/null 2>&1; then
  python3 -m pytest tests -q
fi
