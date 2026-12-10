"""Command line entry points for verification and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._runtime import ensure_site_packages
from .benchmark import BenchmarkWorkload, run_benchmark
from .trainer import TrainingConfig, run_training, write_report


def _add_verify_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--input-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--microbatch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--algorithm",
        choices=("reuse_fgsm", "same_step_fgsm", "normal"),
        default="reuse_fgsm",
    )
    parser.add_argument("--backend", choices=("process", "thread", "inline"), default="process")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output", required=True, help="JSON report path")


def _add_benchmark_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", default="2,4,8", help="comma-separated worker counts")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--microbatch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backend", choices=("thread", "process", "inline"), default="thread")
    parser.add_argument("--output", default="artifacts/benchmark-report.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m advbind",
        description="Identity-bound adversarial training across re-sharded workers",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser("verify", help="run one worker topology and write a trajectory")
    _add_verify_parser(verify)
    benchmark = subparsers.add_parser("benchmark", help="measure throughput and memory gates")
    _add_benchmark_parser(benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_site_packages()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify":
        config = TrainingConfig(
            seed=args.seed,
            sample_count=args.samples,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            num_classes=args.classes,
            epsilon=args.epsilon,
            steps=args.steps,
            workers=args.workers,
            microbatch_size=args.microbatch_size,
            learning_rate=args.lr,
            algorithm=args.algorithm,
            dtype="float64",
            backend=args.backend,
            run_id=args.run_id or f"verify-w{args.workers}-{args.algorithm}",
        )
        report = run_training(config)
        path = write_report(report, args.output)
        print(
            json.dumps(
                {
                    "output": str(path),
                    "run_id": report["run_id"],
                    "workers": args.workers,
                    "algorithm": args.algorithm,
                    "binding_ok": report["binding_ok"],
                    "final_parameter_norm": float(
                        sum(value * value for value in report["final_parameters"]) ** 0.5
                    ),
                    "runner_wall_seconds": report["runner_wall_seconds"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if report["binding_ok"] else 1

    if args.command == "benchmark":
        worker_counts = tuple(int(value) for value in args.workers.split(",") if value.strip())
        workload = BenchmarkWorkload(
            sample_count=args.samples,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            num_classes=args.classes,
            epsilon=args.epsilon,
            learning_rate=args.lr,
            microbatch_size=args.microbatch_size,
            seed=args.seed,
            warmup_steps=args.warmup_steps,
            measured_steps=args.measured_steps,
            repeats=args.repeats,
            backend=args.backend,
        )
        report = run_benchmark(worker_counts=worker_counts, workload=workload)
        path = write_report(report, args.output)
        print(json.dumps({"output": str(path), "passed": report["passed"],
                          "worst_throughput_ratio": report["worst_throughput_ratio"],
                          "worst_memory_ratio_rss": report["worst_memory_ratio_rss"]},
                         ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
