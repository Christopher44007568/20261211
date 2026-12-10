"""Command-line entry point."""

from __future__ import annotations

import argparse

from .benchmark import main as benchmark_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blockprecond", description="Block preconditioned optimizer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark_parser = subparsers.add_parser("benchmark", help="run the performance gate")
    benchmark_parser.add_argument("--n-params", type=int, default=1_048_576)
    benchmark_parser.add_argument("--nodes", type=int, default=4)
    benchmark_parser.add_argument("--rounds", type=int, default=31)
    benchmark_parser.add_argument("--warmup", type=int, default=7)
    benchmark_parser.add_argument("--output", type=str, default="")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        return benchmark_main(
            [
                "--n-params",
                str(args.n_params),
                "--nodes",
                str(args.nodes),
                "--rounds",
                str(args.rounds),
                "--warmup",
                str(args.warmup),
                "--output",
                args.output,
            ]
        )
    parser.error(f"unknown command {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
