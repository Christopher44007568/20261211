#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="${HOME}/.local/bin:${HOME}/go/bin:${PATH}"

mkdir -p bin artifacts

echo "== gofmt =="
unformatted="$(gofmt -l .)"
if [[ -n "${unformatted}" ]]; then
  echo "Files are not gofmt-formatted:"
  echo "${unformatted}"
  exit 1
fi

echo "== go vet =="
go vet ./...

echo "== unit and equivalence tests =="
go test -count=1 ./...

echo "== build commands =="
go build -o bin/dwarfline ./cmd/dwarfline
go build -o bin/dwarflinebench ./cmd/dwarflinebench
go build -o bin/dwarfgen ./cmd/dwarfgen

echo "== generated multi-CU smoke =="
./bin/dwarfgen --units 2 --records 20000 --out artifacts/generated.line
./bin/dwarfline --format=json artifacts/generated.line > artifacts/generated-report.json
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("artifacts/generated-report.json").read_text())
if report.get("error"):
    raise SystemExit(f"generated report has error: {report['error']}")
if len(report["units"]) != 2:
    raise SystemExit(f"unit count = {len(report['units'])}, want 2")
expected_records = 2 * (20_000 + 1)
if len(report["records"]) != expected_records:
    raise SystemExit(f"record count = {len(report['records'])}, want {expected_records}")
if report["records"][0]["address"] != 0x1001:
    raise SystemExit(f"first address = {hex(report['records'][0]['address'])}")
if report["records"][20_001]["address"] != 0x101001:
    raise SystemExit(f"second CU first address = {hex(report['records'][20_001]['address'])}")
print(f"generated smoke OK: {expected_records} records across 2 isolated units")
PY

echo "== throughput and memory gate =="
./bin/dwarflinebench \
  --units 1 \
  --records 1_000_000 \
  --runs 9 \
  --gate-stat best \
  --out artifacts/dwarfline-benchmark.json

echo "== all checks passed =="
echo "Reports: artifacts/generated-report.json, artifacts/dwarfline-benchmark.json"
