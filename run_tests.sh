#!/usr/bin/env bash
# One-command acceptance for smtpstream:
#   build (static + shared libs, C test, native CLI, bench)
#   -> C unit / split-equivalence tests
#   -> AddressSanitizer + UBSan run
#   -> Python differential fuzz vs independent whole-file reference
#   -> CLI contract tests (native binary + python -m smtpstream)
#   -> throughput / state gate benchmark with JSON report
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
mkdir -p artifacts

export CC="${CC:-cc}"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
FUZZ_ROUNDS="${FUZZ_ROUNDS:-1000}"

echo "== [1/6] build =="
make all 2>&1 | tee artifacts/build.log

echo "== [2/6] C unit + exhaustive split tests =="
./build/test_smtp 2>&1 | tee artifacts/test.log

echo "== [3/6] AddressSanitizer + UBSan =="
make asan 2>&1 | tee artifacts/asan.log

echo "== [4/6] differential fuzz (${FUZZ_ROUNDS} streams) =="
python3 tests/fuzz_diff.py --rounds "$FUZZ_ROUNDS" 2>&1 | tee artifacts/fuzz.log

echo "== [5/6] CLI contract tests =="
python3 tests/test_cli.py 2>&1 | tee artifacts/cli.log

echo "== [6/6] throughput and state gate =="
make bench 2>&1 | tee artifacts/bench.log

echo
echo "ALL SMTPSTREAM ACCEPTANCE STAGES PASSED"
echo "reports: artifacts/benchmark-report.json"
echo "logs:    artifacts/{build,test,asan,fuzz,cli,bench}.log"
