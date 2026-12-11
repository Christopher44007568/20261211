"""Command-line interface for transition statistics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .benchmark import run_benchmark
from .counter import TransitionCounter
from .io import load_document, parse_text_document


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="state-transitions",
        description="Count sparse multi-state transitions and compute probabilities/confidence.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compute = subparsers.add_parser("compute", help="compute a report from JSON or JSONL")
    compute.add_argument("--input", "-i", default="-", help="input file, or - for stdin")
    compute.add_argument("--output", "-o", help="output JSON path; defaults to stdout")
    compute.add_argument(
        "--missing-policy",
        choices=("break", "error", "explicit"),
        default="break",
        help="how to handle missing state observations (default: break the adjacency)",
    )
    compute.add_argument("--confidence-level", type=float, default=0.95)
    compute.add_argument("--min-row-support", type=int, default=30)

    bench = subparsers.add_parser("benchmark", help="run the throughput benchmark")
    bench.add_argument("--transitions", type=int, default=1_500_000)
    bench.add_argument("--states", type=int, default=64)
    bench.add_argument("--rounds", type=int, default=5)
    bench.add_argument("--threshold", type=int, default=1_500_000)
    bench.add_argument("--output", "-o", default="artifacts/benchmark-report.json")

    checkpoint = subparsers.add_parser("checkpoint", help="save a checkpoint from an input document")
    checkpoint.add_argument("--input", "-i", required=True)
    checkpoint.add_argument("--output", "-o", required=True)
    checkpoint.add_argument("--missing-policy", choices=("break", "error", "explicit"), default="break")
    return parser


def _load_cli_document(input_path: str):
    if input_path == "-":
        return parse_text_document(sys.stdin.read())
    return load_document(Path(input_path))


def _write_json(path: str | None, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compute":
        document = _load_cli_document(args.input)
        counter = TransitionCounter(
            missing_policy=args.missing_policy,
            confidence_level=args.confidence_level,
            min_row_support=args.min_row_support,
        )
        from .io import add_document

        add_document(counter, document)
        report = counter.report().as_dict()
        _write_json(args.output, report)
        return 0

    if args.command == "benchmark":
        report = run_benchmark(
            transitions=args.transitions,
            state_count=args.states,
            rounds=args.rounds,
            threshold=args.threshold,
        )
        _write_json(args.output, report)
        return 0 if report["passed"] else 1

    if args.command == "checkpoint":
        document = _load_cli_document(args.input)
        counter = TransitionCounter(missing_policy=args.missing_policy)
        from .io import add_document

        add_document(counter, document)
        counter.save_checkpoint(args.output)
        print(json.dumps({"checkpoint": args.output, "edges": counter.edge_count}, ensure_ascii=False))
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
