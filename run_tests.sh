#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "== gofmt =="
UNFORMATTED="$(gofmt -l .)"
if [[ -n "$UNFORMATTED" ]]; then
  echo "Files need formatting:"
  echo "$UNFORMATTED"
  exit 1
fi

echo "== go vet =="
go vet ./...

echo "== go test =="
go test ./... -count=1

echo "== benchmark smoke =="
go test ./promql -run '^$' -bench='BenchmarkParseCorpus|BenchmarkParseComplex|BenchmarkParseSimple' -benchtime=100ms -count=1
