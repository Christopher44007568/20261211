#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PATH="/home/hj/.local/bin:$PATH"

echo "== gofmt =="
unformatted="$(gofmt -l cmd internal)"
if [[ -n "${unformatted}" ]]; then
  echo "gofmt reported unformatted files:"
  echo "${unformatted}"
  exit 1
fi

echo "== go vet =="
go vet ./...

echo "== go tests =="
go test -count=1 ./...

echo "== end-to-end acceptance =="
python3 acceptance.py
