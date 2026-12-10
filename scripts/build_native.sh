#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$DISTILL_SHARD_ROOT"
python3 -m distill_shard build-native
