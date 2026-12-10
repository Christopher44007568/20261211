#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
cd "$DISTILL_SHARD_ROOT"
python3 -m pytest tests -q "$@"
