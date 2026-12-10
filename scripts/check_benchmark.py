#!/usr/bin/env python3
"""Validate a text_rope benchmark JSON report against its stated gates."""

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} BENCHMARK_JSON", file=sys.stderr)
        return 2

    path = Path(sys.argv[1])
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)

    limits = report["limits"]
    timing = report["timing_us"]
    failures = []

    for operation in ("concat_append", "concat_halves",
                       "slice_random", "slice_empty"):
        p99 = timing[operation]["p99"]
        if p99 >= limits["p99_us"]:
            failures.append(
                f"{operation} p99={p99:.3f}us >= {limits['p99_us']:.3f}us"
            )
        print(
            f"  {operation:15s} p50={timing[operation]['p50']:8.3f}us "
            f"p99={p99:8.3f}us max={timing[operation]['max']:8.3f}us"
        )

    memory = report["memory"]
    ratio = memory["ratio"]
    if ratio >= limits["memory_ratio"]:
        failures.append(
            f"memory ratio={ratio:.4f} >= {limits['memory_ratio']:.3f}"
        )
    print(
        f"  memory ratio={ratio:.4f} "
        f"allocated={memory['allocated_bytes']} "
        f"input={memory['input_text_bytes']}"
    )

    if not report["gates"].get("correctness_pass", False):
        failures.append("benchmark correctness verification failed")
    if not report["gates"].get("all_pass", False):
        failures.append("benchmark reported all_pass=false")

    if failures:
        for failure in failures:
            print(f"BENCHMARK GATE FAIL: {failure}", file=sys.stderr)
        return 1

    print(
        f"BENCHMARK GATE PASS: p99 < {limits['p99_us']:g}us, "
        f"memory ratio < {limits['memory_ratio']:g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
