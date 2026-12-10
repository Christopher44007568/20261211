#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

./run_tests.sh

mkdir -p build artifacts
go build -o build/promqlparse ./cmd/promqlparse
go build -o build/promqlbench ./cmd/promqlbench

python3 - <<'PY'
import json
import pathlib
import subprocess
import sys

binary = pathlib.Path("build/promqlparse").resolve()


def parse(query: str | None = None, stdin: str | None = None, *args: str):
    command = [str(binary), *args]
    if query is not None:
        command.extend(["--query", query])
    if stdin is not None:
        command.append("--stdin")
    return subprocess.run(command, input=stdin, text=True, capture_output=True, check=False)


success = parse("sum by (job) (rate(http_requests_total[5m]))")
assert success.returncode == 0, success.stderr
envelope = json.loads(success.stdout)
assert envelope["ok"] is True
ast = envelope["result"]["ast"]
assert ast["type"] == "aggregate"
assert ast["op"] == "sum"
assert ast["grouping"] == ["job"]
assert ast["expr"]["args"][0]["duration"]["milliseconds"] == 300000

case = parse("Rate{Rate=\"x\"}")
assert case.returncode == 0, case.stderr
case_ast = json.loads(case.stdout)["result"]["ast"]
assert case_ast["name"] == "Rate"
assert case_ast["matchers"][0]["name"] == "Rate"

unknown = parse("Rate(up)")
assert unknown.returncode == 2
unknown_error = json.loads(unknown.stdout)["error"]
assert unknown_error["code"] == "UNKNOWN_FUNCTION"
assert unknown_error["position"]["start"] == 0

empty = parse(stdin="")
assert empty.returncode == 2
empty_error = json.loads(empty.stdout)["error"]
assert empty_error["code"] == "EMPTY_QUERY"

cases = [
    ("(", "UNCLOSED_PARENTHESIS", 1),
    ("(up", "UNCLOSED_PARENTHESIS", 3),
    ("up[5m", "UNCLOSED_BRACKET", 5),
    ('"x', "UNCLOSED_STRING", 0),
    ("up down", "UNEXPECTED_TOKEN", 3),
]
for query, code, offset in cases:
    failed = parse(query)
    assert failed.returncode == 2, (query, failed.stdout, failed.stderr)
    error = json.loads(failed.stdout)["error"]
    assert error["code"] == code, (query, error)
    assert error["position"]["start"] == offset, (query, error)

stdin_result = parse(stdin='rate(up{job="api"}[5m])')
assert stdin_result.returncode == 0, stdin_result.stderr
assert json.loads(stdin_result.stdout)["ok"] is True

print("CLI contract checks passed")
PY

./build/promqlbench \
  --queries 100000 \
  --warmup 1000 \
  --gate-qps 100000 \
  --max-alloc-bytes 65536 \
  | tee artifacts/benchmark-report.json

echo "Acceptance checks passed"
