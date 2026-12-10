#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

unformatted=$(gofmt -l .)
if [[ -n "$unformatted" ]]; then
  echo "gofmt needs formatting:" >&2
  echo "$unformatted" >&2
  exit 1
fi

go vet ./...
go test ./... -count=1

go build -o /tmp/hclstream-acceptance ./cmd/hclstream
/tmp/hclstream-acceptance parse testdata/rich.hcl > artifacts/rich-ast.json
python3 - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("artifacts/rich-ast.json").read_text())
items = report["body"]["items"]
if len(items) != 5:
    raise SystemExit(f"expected 5 root items, got {len(items)}")
if len(report["comments"]) < 3:
    raise SystemExit("comments were not retained")
print("CLI JSON smoke check passed")
PY

go test -run '^$' -bench BenchmarkItemSplitterOnly -benchtime=200ms -count=1 | tee artifacts/splitter-bench.txt

echo "All acceptance checks passed"
