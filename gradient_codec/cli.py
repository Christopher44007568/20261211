"""Command-line entry point for the gradient codec package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .acceptance import run_acceptance
from .benchmark import BenchmarkConfig, run_benchmark
from .trainer import LongHorizonConfig, run_long_horizon


def _write_json(path: str | Path, payload: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-worker gradient codec")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("acceptance", help="run all contract checks")

    long_parser = subparsers.add_parser("long-horizon", help="run 300-step comparison")
    long_parser.add_argument("--steps", type=int, default=300)
    long_parser.add_argument("--parameters", type=int, default=4096)
    long_parser.add_argument("--workers", type=int, default=4)
    long_parser.add_argument("--reconcile-every", type=int, default=15)
    long_parser.add_argument("--output", default="artifacts/long-horizon.json")

    bench_parser = subparsers.add_parser("benchmark", help="run paired timing benchmark")
    bench_parser.add_argument("--parameters", type=int, default=4096)
    bench_parser.add_argument("--workers", type=int, default=4)
    bench_parser.add_argument("--steps", type=int, default=300)
    bench_parser.add_argument("--warmup-steps", type=int, default=0)
    bench_parser.add_argument("--repeats", type=int, default=1)
    bench_parser.add_argument("--bandwidth-mbps", type=float, default=16.0)
    bench_parser.add_argument("--latency-ms", type=float, default=0.15)
    bench_parser.add_argument("--output", default="artifacts/benchmark-report.json")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "acceptance":
        report = run_acceptance()
        return 0 if report["passed"] else 1
    if args.command == "long-horizon":
        report = run_long_horizon(
            LongHorizonConfig(
                steps=args.steps,
                parameter_count=args.parameters,
                worker_count=args.workers,
                reconcile_every=args.reconcile_every,
            )
        )
        _write_json(args.output, report)
        print(json.dumps(report["metrics"], ensure_ascii=False, indent=2)[:12000])
        return 0 if report["passed"] else 1
    if args.command == "benchmark":
        report = run_benchmark(
            BenchmarkConfig(
                parameters=args.parameters,
                workers=args.workers,
                steps=args.steps,
                warmup_steps=args.warmup_steps,
                repeats=args.repeats,
                bandwidth_mbps=args.bandwidth_mbps,
                latency_ms=args.latency_ms,
            )
        )
        _write_json(args.output, report)
        print(json.dumps(report["comparison"], ensure_ascii=False, indent=2))
        return 0 if report["comparison"]["passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
