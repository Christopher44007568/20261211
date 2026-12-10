#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
cd "$DISTILL_SHARD_ROOT"
bash scripts/build_native.sh
python3 -m distill_shard.benchmark --check --json-out artifacts/benchmark-report.json "$@"
