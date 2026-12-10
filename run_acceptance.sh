#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
cd "$DISTILL_SHARD_ROOT"
bash scripts/build_native.sh
python3 -m pytest tests -q
python3 acceptance.py
