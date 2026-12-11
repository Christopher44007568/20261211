#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p artifacts bin

echo "== gofmt =="
gofmt -w cmd snapshot

echo "== go vet =="
go vet ./...

echo "== go test with race detector =="
go test -race -count=1 ./...

echo "== build =="
go build -o bin/evalplatform ./cmd/evalplatform

echo "== deterministic consistency demo =="
./bin/evalplatform demo \
  --output artifacts/demo-report.json

echo "== 2,000,000 event benchmark =="
./bin/evalplatform benchmark \
  --events 2000000 \
  --workers "${BENCH_WORKERS:-16}" \
  --chunk-size 10000 \
  --samples 10000 \
  --output artifacts/benchmark-report.json

echo "== report assertions =="
bash scripts/check_reports.sh
