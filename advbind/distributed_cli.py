"""Module entry point launched by ``torch.distributed.run``."""

from __future__ import annotations

import argparse
import json
import sys

from ._runtime import ensure_site_packages
from .benchmark import BenchmarkWorkload
from .distributed import run_distributed_benchmark_mode, run_distributed_verify
from .trainer import TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distributed advbind worker entry")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify")
    verify.add_argument("--workers", type=int, required=True)
    verify.add_argument("--steps", type=int, default=6)
    verify.add_argument("--samples", type=int, default=128)
    verify.add_argument("--input-dim", type=int, default=16)
    verify.add_argument("--hidden-dim", type=int, default=32)
    verify.add_argument("--classes", type=int, default=4)
    verify.add_argument("--epsilon", type=float, default=0.05)
    verify.add_argument("--lr", type=float, default=0.02)
    verify.add_argument("--microbatch-size", type=int, default=32)
    verify.add_argument("--seed", type=int, default=20261211)
    verify.add_argument("--algorithm", choices=("reuse_fgsm", "same_step_fgsm", "normal"),
                        default="reuse_fgsm")
    verify.add_argument("--run-id", default=None)
    verify.add_argument("--output", required=True)

    bench = sub.add_parser("benchmark-mode")
    bench.add_argument("--mode", choices=("normal", "adversarial"), required=True)
    bench.add_argument("--workers", type=int, required=True)
    bench.add_argument("--samples", type=int, default=1024)
    bench.add_argument("--input-dim", type=int, default=128)
    bench.add_argument("--hidden-dim", type=int, default=256)
    bench.add_argument("--classes", type=int, default=10)
    bench.add_argument("--epsilon", type=float, default=0.05)
    bench.add_argument("--lr", type=float, default=0.02)
    bench.add_argument("--microbatch-size", type=int, default=128)
    bench.add_argument("--seed", type=int, default=20261211)
    bench.add_argument("--warmup-steps", type=int, default=3)
    bench.add_argument("--measured-steps", type=int, default=10)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_site_packages()
    args = build_parser().parse_args(argv)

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
            backend="process",
            run_id=args.run_id or f"dist-verify-w{args.workers}",
            verify_digests=True,
        )
        report = run_distributed_verify(config, args.output)
        if report is not None:
            print(json.dumps({"output": args.output, "binding_ok": report["binding_ok"],
                              "wall": report.get("runner_wall_seconds")}, ensure_ascii=False))
        return 0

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
        backend="process",
    )
    report = run_distributed_benchmark_mode(args.mode, args.workers, workload, args.output)
    if report is not None:
        print(json.dumps({"output": args.output, "mode": args.mode,
                          "samples_per_hour": report["samples_per_hour"],
                          "rss_kib": report["max_worker_peak_rss_kib"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
