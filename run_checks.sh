#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 -m compileall -q jwt_decomposer tests acceptance.py benchmarks
python3 acceptance.py
python3 benchmarks/bench_throughput.py --count 50000 --output artifacts/benchmark-report.json
