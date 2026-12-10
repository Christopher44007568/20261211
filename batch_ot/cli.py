"""Command-line entry point for benchmarks and diagnostics."""

from __future__ import annotations

import sys
from typing import Sequence

from .benchmark import main as benchmark_main

HELP = """\
batch-ot — sharded batch optimal-transport allocator

Usage:
  batch-ot bench [benchmark options]   Run throughput/memory benchmark
  python -m batch_ot [benchmark options]
  python examples/quickstart.py       Run a small feature allocation demo
  python acceptance.py                Run all acceptance gates

Benchmark options are documented by:
  python -m batch_ot.benchmark --help
"""


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in {"-h", "--help", "help"}:
        print(HELP)
        return 0
    if arguments[0] in {"bench", "benchmark"}:
        return benchmark_main(arguments[1:])
    return benchmark_main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
