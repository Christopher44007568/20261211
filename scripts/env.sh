#!/usr/bin/env bash
# Shared PYTHONPATH setup for running from a fresh clone.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DISTILL_SHARD_ROOT="$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

for site_path in \
  "$HOME/.local/lib/python3.12/site-packages" \
  "/home/hj/.local/lib/python3.12/site-packages" \
  "/usr/local/lib/python3.12/dist-packages" \
  "/usr/lib/python3/dist-packages"; do
  if [ -d "$site_path" ]; then
    export PYTHONPATH="$site_path:$PYTHONPATH"
  fi
done

export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
