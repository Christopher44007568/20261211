#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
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

python3 -m unittest discover -s tests -v
if python3 -m pytest --version >/dev/null 2>&1; then
  python3 -m pytest tests -q
fi
