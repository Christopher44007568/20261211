"""Command-line entry points for DCGN."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .benchmark import main as benchmark_main
from .recovery_demo import main as recovery_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dcgn",
        description="Distributed channel-group normalization tools",
    )
    parser.add_argument("--version", action="version", version=f"dcgn {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark = subparsers.add_parser("benchmark", help="Run the performance/memory gate")
    benchmark.add_argument("--repeats", type=int, default=7)
    benchmark.add_argument("--sample-count", type=int, default=16)
    benchmark.add_argument("--channels", type=int, default=64)
    benchmark.add_argument("--spatial-count", type=int, default=4096)
    benchmark.add_argument("--group-count", type=int, default=8)
    benchmark.add_argument("--node-count", type=int, default=4)
    benchmark.add_argument("--json", type=Path, default=None)
    benchmark.add_argument("--memory-probe", action="store_true")

    recovery = subparsers.add_parser("recovery-demo", help="Run crash/resume demonstration")
    recovery.add_argument("--workdir", type=Path, required=True)
    recovery.add_argument("--stage", choices=["first", "resume"], required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        forwarded = [
            "--repeats",
            str(args.repeats),
            "--sample-count",
            str(args.sample_count),
            "--channels",
            str(args.channels),
            "--spatial-count",
            str(args.spatial_count),
            "--group-count",
            str(args.group_count),
            "--node-count",
            str(args.node_count),
        ]
        if args.json is not None:
            forwarded.extend(["--json", str(args.json)])
        if args.memory_probe:
            forwarded.append("--memory-probe")
        return benchmark_main(forwarded)
    if args.command == "recovery-demo":
        return recovery_main(["--workdir", str(args.workdir), "--stage", args.stage])
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
