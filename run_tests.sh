#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

mkdir -p build artifacts
export AGREEMENT_BIN="$ROOT/build/agreement"

echo "==> Go formatting check"
unformatted="$(gofmt -l cmd internal)"
if [[ -n "$unformatted" ]]; then
  echo "Files are not gofmt-formatted:"
  echo "$unformatted"
  exit 1
fi

echo "==> Go vet"
go vet ./...

echo "==> Go unit and equivalence tests"
go test ./... -count=1

echo "==> Core AddPair throughput benchmark gate"
go test ./internal/agreement -run '^$' \
  -bench 'BenchmarkEvaluatorAddPair' -benchtime=1s -count=1 \
  | tee artifacts/add-pair-bench.log
python3 - <<'PY'
import re
from pathlib import Path

text = Path("artifacts/add-pair-bench.log").read_text(encoding="utf-8")
rows = re.findall(
    r"BenchmarkEvaluatorAddPair-\d+\s+\d+\s+([0-9]+(?:\.[0-9]+)?)\s+ns/op",
    text,
)
if not rows:
    raise SystemExit("missing AddPair benchmark ns/op result")
best_ns_per_pair = min(float(value) for value in rows)
pairs_per_second = 1_000_000_000.0 / best_ns_per_pair
print(f"core AddPair best={best_ns_per_pair:.1f} ns/pair "
      f"equivalent={pairs_per_second:,.0f} pairs/s")
if pairs_per_second < 1_000_000:
    raise SystemExit(f"core throughput {pairs_per_second:.0f} pairs/s below 1,000,000")
PY

echo "==> Build agreement CLI"
go build -o "$AGREEMENT_BIN" ./cmd/agreement

echo "==> Independent Python differential, shard, unit and throughput acceptance"
python3 tests/acceptance.py

echo "==> All measurement agreement checks passed"
