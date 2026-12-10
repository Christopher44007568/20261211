#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! python3 -c "import torch" >/dev/null 2>&1; then
  for site in /home/*/.local/lib/python3.12/site-packages \
              "$HOME/.local/lib/python3.12/site-packages"; do
    if [ -d "$site/torch" ]; then
      export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
      break
    fi
  done
fi

python3 -m qat_perchannel.build_native
