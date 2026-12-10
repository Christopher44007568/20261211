"""Run the throughput benchmark and write a JSON report."""

from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from competing_risks.benchmark import run_standard_benchmarks  # noqa: E402


def main() -> int:
    result = run_standard_benchmarks()
    output = ROOT / "artifacts" / "benchmark-report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    mixed = result["mixed_dense_times"]
    high = result["high_cardinality"]
    print(f"mixed median: {mixed['median_records_per_second']:,.0f} records/s")
    print(f"high-cardinality median: {high['median_records_per_second']:,.0f} records/s")
    print(f"report: {output}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
