"""Command-line entry point for CIF computation and throughput benchmarking."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .benchmark import run_standard_benchmarks
from .engine import compute_cif
from .io import iter_jsonl, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="competing-risks-cif",
        description="Build competing-risk cumulative incidence curves from event streams.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compute = subparsers.add_parser("compute", help="Compute a CIF report from JSONL records")
    compute.add_argument("--input", required=True, help="JSONL path; use - for stdin")
    compute.add_argument("--output", help="Optional JSON report path")

    benchmark = subparsers.add_parser("benchmark", help="Run update throughput benchmarks")
    benchmark.add_argument("--mixed-records", type=int, default=3_000_000)
    benchmark.add_argument("--high-cardinality-records", type=int, default=1_500_000)
    benchmark.add_argument("--output", default="artifacts/benchmark-report.json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compute":
        if args.input == "-":
            records = (json.loads(line) for line in sys.stdin if line.strip())
        else:
            records = iter_jsonl(Path(args.input))
        report = compute_cif(records)
        payload = report.as_dict()
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        if args.output:
            write_json(args.output, payload)
            print(f"wrote {args.output}")
        else:
            print(text)
        return 0

    if args.command == "benchmark":
        result = run_standard_benchmarks(
            mixed_count=args.mixed_records,
            high_cardinality_count=args.high_cardinality_records,
        )
        write_json(args.output, result)
        mixed = result["mixed_dense_times"]
        high = result["high_cardinality"]
        print(
            "mixed "
            f"{mixed['median_records_per_second']:,.0f} records/s median "
            f"(best {mixed['best_records_per_second']:,.0f})"
        )
        print(
            "high-cardinality "
            f"{high['median_records_per_second']:,.0f} records/s median "
            f"(best {high['best_records_per_second']:,.0f})"
        )
        print(f"report: {args.output}")
        return 0 if result["ok"] else 1

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
