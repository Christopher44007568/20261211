"""Command-line interface for JSONL evidence streams and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .tracker import BayesFactorTracker


def read_records(path: str) -> list[Any]:
    if path == "-":
        text = sys.stdin.read()
    else:
        text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        records: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
        return records
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bayes_factor", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    calc = subparsers.add_parser("calc", help="process a JSONL evidence stream")
    calc.add_argument("--input", "-i", required=True, help="JSONL file, or - for stdin")
    calc.add_argument("--output", "-o", help="write JSON report to this path")
    calc.add_argument("--prior-scale", default="1", help="total Beta concentration, e.g. 1 or 1e-300")
    calc.add_argument("--prior-alpha", default=None)
    calc.add_argument("--prior-beta", default=None)
    calc.add_argument("--credible-level", type=float, default=0.95)

    bench = subparsers.add_parser("benchmark", help="run the update throughput gate")
    bench.add_argument("--n", type=int, default=1_000_000)
    bench.add_argument("--reps", type=int, default=5)
    bench.add_argument("--gate", type=float, default=1_000_000)
    bench.add_argument("--output", default="artifacts/benchmark-report.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "benchmark":
        from .benchmark import main as benchmark_main
        return benchmark_main([
            "--n", str(args.n), "--reps", str(args.reps),
            "--gate", str(args.gate), "--output", args.output,
        ])

    records = read_records(args.input)
    tracker = BayesFactorTracker(
        prior_scale=args.prior_scale,
        prior_alpha=args.prior_alpha,
        prior_beta=args.prior_beta,
        credible_level=args.credible_level,
    )
    applied = tracker.update_many(records)
    report = tracker.result().to_dict()
    report["input_records"] = len(records)
    report["applied_observations"] = applied
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
