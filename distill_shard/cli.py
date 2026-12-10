"""Command-line entry points for verification and benchmarking."""

from __future__ import annotations

import argparse
import sys

from .benchmark import main as benchmark_main
from .native import build_native_library
from .verification import main as acceptance_main


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "benchmark":
        return benchmark_main(arguments[1:])

    parser = argparse.ArgumentParser(prog="python -m distill_shard")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("acceptance", help="run all correctness, recovery, and performance checks")
    benchmark_parser = subparsers.add_parser("benchmark", help="run the throughput/memory benchmark")
    benchmark_parser.add_argument("benchmark_args", nargs=argparse.REMAINDER)
    subparsers.add_parser("build-native", help="build the optional fused C++ kernel")

    args = parser.parse_args(arguments)
    if args.command == "acceptance":
        return acceptance_main()
    if args.command == "build-native":
        path = build_native_library(verbose=True)
        print(path)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
