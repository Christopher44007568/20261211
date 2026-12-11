"""Command-line interface for JSONL evaluation and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .model import EvaluatorConfig
from .pipeline import evaluate_records, iter_jsonl_records
from .benchmark import main as benchmark_main


def _load_records(path: str) -> list[dict[str, Any]]:
    if path == "-":
        return [json.loads(line) for line in sys.stdin if line.strip()]
    source = Path(path)
    if source.suffix.lower() in {".jsonl", ".ndjson", ".txt"}:
        return list(iter_jsonl_records(str(source)))
    data = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return data["records"]
    raise ValueError("Input JSON must be a record list, a JSONL file, or an object with 'records'")


def _evaluate(args: argparse.Namespace) -> int:
    config = EvaluatorConfig(
        confidence=args.confidence,
        deduplicate_votes=not args.no_dedupe,
        duplicate_policy=args.policy,
        ranking_basis=args.ranking_basis,
    )
    records = _load_records(args.input)
    report = evaluate_records(records, config)
    text = report.to_json()
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pair_preference")
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a JSON/JSONL comparison dataset")
    evaluate.add_argument("input", help="JSONL path, JSON record list, or '-' for stdin")
    evaluate.add_argument("--output", default=None, help="Write JSON report to this path")
    evaluate.add_argument("--confidence", type=float, default=0.95, choices=(0.90, 0.95, 0.99))
    evaluate.add_argument("--no-dedupe", action="store_true", help="Disable vote identity deduplication")
    evaluate.add_argument("--policy", choices=("vote_id", "content", "none"), default="vote_id")
    evaluate.add_argument(
        "--ranking-basis",
        choices=("tie_adjusted", "strict_win", "decisive_win", "position_balanced"),
        default="tie_adjusted",
    )
    evaluate.set_defaults(func=_evaluate)

    benchmark = subparsers.add_parser("benchmark", help="Run deterministic throughput benchmark")
    benchmark.add_argument("--records", type=int, default=2_000_000)
    benchmark.add_argument("--models", type=int, default=64)
    benchmark.add_argument("--duplicate-ratio", type=float, default=0.10)
    benchmark.add_argument("--repeats", type=int, default=5)
    benchmark.add_argument("--target", type=int, default=2_000_000)
    benchmark.add_argument("--seed", type=int, default=20261211)
    benchmark.add_argument("--output", type=Path, default=None)
    benchmark.set_defaults(func=lambda args: benchmark_main([
        "--records", str(args.records),
        "--models", str(args.models),
        "--duplicate-ratio", str(args.duplicate_ratio),
        "--repeats", str(args.repeats),
        "--target", str(args.target),
        "--seed", str(args.seed),
        *(["--output", str(args.output)] if args.output else []),
    ]))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
