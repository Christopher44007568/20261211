#!/usr/bin/env python3
"""Independent acceptance checks for the C++ batch convex hull project.

The geometric oracle here is a separate Python implementation of the canonical
lexicographic monotone-chain convention. It is not linked with the C++ code.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CLI = BUILD / "hull_batch"
TESTS = BUILD / "hull_tests"
BENCH = BUILD / "hull_bench"
ARTIFACTS = ROOT / "artifacts"


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def reference_hull(points, mode: str):
    """Return canonical IDs for strict vertices or all boundary points."""
    ordered = sorted(
        ((index, point) for index, point in enumerate(points)),
        key=lambda item: (item[1][0], item[1][1], item[0]),
    )
    unique = []
    seen = set()
    for item in ordered:
        point = item[1]
        if point not in seen:
            seen.add(point)
            unique.append(item)

    if not unique:
        return []
    if len(unique) == 1:
        return [unique[0][0]]

    if mode == "boundary" and len(unique) >= 3:
        first = unique[0][1]
        second = unique[1][1]
        if all(cross(first, second, item[1]) == 0 for item in unique[2:]):
            return [item[0] for item in unique]

    pop_when_non_left = mode == "strict"

    def chain(sequence):
        result = []
        for item in sequence:
            while len(result) >= 2:
                turn = cross(result[-2][1], result[-1][1], item[1])
                should_pop = turn <= 0 if pop_when_non_left else turn < 0
                if not should_pop:
                    break
                result.pop()
            result.append(item)
        return result

    lower = chain(unique)
    upper = chain(list(reversed(unique)))
    if len(unique) == 2:
        return [lower[0][0], upper[0][0]]
    return [item[0] for item in lower[:-1]] + [
        item[0] for item in upper[:-1]
    ]


def run_command(command, *, input_text=None, timeout=180):
    process = subprocess.run(
        command,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        cwd=ROOT,
    )
    if process.returncode != 0:
        raise AssertionError(
            f"command failed ({process.returncode}): {' '.join(map(str, command))}\n"
            f"stdout:\n{process.stdout[-4000:]}\nstderr:\n{process.stderr[-4000:]}"
        )
    return process


def run_cli_batches(batches, mode, duplicates="lowest"):
    payload = json.dumps({"batches": batches}, separators=(",", ":"))
    command = [
        str(CLI),
        "--output-format",
        "json",
        "--mode",
        mode,
        "--duplicates",
        duplicates,
    ]
    process = run_command(command, input_text=payload)
    try:
        return json.loads(process.stdout)["batches"]
    except json.JSONDecodeError as error:
        raise AssertionError(f"CLI did not return JSON: {error}\n{process.stdout}")


def check_hand_cases():
    cases = [
        ([], "strict", []),
        ([(7, -3)], "strict", [0]),
        ([(2, 2), (-1, -1)], "strict", [1, 0]),
        (
            [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)],
            "strict",
            [0, 2, 3, 5],
        ),
        (
            [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)],
            "boundary",
            [0, 1, 2, 3, 4, 5],
        ),
        (
            [(0, 0), (0, 0), (1, 0), (0, 1), (1, 0)],
            "strict",
            [0, 2, 3],
        ),
        (
            [
                (-1_000_000_000_000_000_000, 0),
                (0, 1),
                (1_000_000_000_000_000_000, 0),
            ],
            "strict",
            [0, 2, 1],
        ),
        (
            [
                (-(2**63), -(2**63)),
                (0, 0),
                (2**63 - 1, 2**63 - 1),
            ],
            "strict",
            [0, 2],
        ),
        (
            [(0.0, 0.0), (0.1, 0.1), (0.2, 0.2)],
            "boundary",
            [0, 1, 2],
        ),
        (
            [(0.0, 0.0), (1e-9, 0.0), (2e-9, 1e-18)],
            "strict",
            [0, 1, 2],
        ),
    ]
    for points, mode, expected in cases:
        results = run_cli_batches([{"points": [[x, y] for x, y in points]}], mode)
        actual = results[0]["ids"]
        if actual != expected:
            raise AssertionError(
                f"hand case {mode} {points} expected {expected}, got {actual}"
            )

    isolation_batches = [
        {
            "points": [[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]],
            "mode": "boundary",
        },
        {
            "points": [[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]],
            "mode": "strict",
        },
        {
            "points": [[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]],
            "mode": "boundary",
        },
    ]
    results = run_cli_batches(isolation_batches, "strict")
    # Per-batch JSON options override the global strict default.
    expected = [
        [0, 1, 2, 3, 4, 5],
        [0, 2, 3, 5],
        [0, 1, 2, 3, 4, 5],
    ]
    actual = [item["ids"] for item in results]
    if actual != expected:
        raise AssertionError(f"batch isolation mismatch: {actual} != {expected}")


def check_random_differential():
    rng = random.Random(50044)
    batches = []
    expected_strict = []
    expected_boundary = []

    for trial in range(240):
        kind = trial % 5
        n = rng.randrange(0, 90)
        points = []
        if kind == 0:
            points = [(rng.randint(-10000, 10000), rng.randint(-10000, 10000))
                      for _ in range(n)]
        elif kind == 1:
            slope = rng.randint(-5, 5)
            intercept = rng.randint(-100, 100)
            xs = [rng.randint(-50, 50) for _ in range(n)]
            points = [(x, slope * x + intercept) for x in xs]
        elif kind == 2:
            base_x = rng.randint(-10**12, 10**12)
            base_y = rng.randint(-10**12, 10**12)
            points = [
                (base_x + rng.randint(-3, 3), base_y + rng.randint(-3, 3))
                for _ in range(n)
            ]
        elif kind == 3:
            points = [(rng.randint(-20, 20), rng.randint(-20, 20))
                      for _ in range(n)]
            if points:
                points.extend([points[0]] * rng.randint(1, 5))
        else:
            points = [(rng.randint(-10**9, 10**9), rng.randint(-10**9, 10**9))
                      for _ in range(n)]

        batches.append({"points": [[x, y] for x, y in points]})
        expected_strict.append(reference_hull(points, "strict"))
        expected_boundary.append(reference_hull(points, "boundary"))

    strict_results = run_cli_batches(batches, "strict")
    boundary_results = run_cli_batches(batches, "boundary")
    for i, (actual, expected) in enumerate(
        zip((item["ids"] for item in strict_results), expected_strict)
    ):
        if actual != expected:
            raise AssertionError(
                f"strict differential batch {i}: expected {expected}, got {actual}"
            )
    for i, (actual, expected) in enumerate(
        zip((item["ids"] for item in boundary_results), expected_boundary)
    ):
        if actual != expected:
            raise AssertionError(
                f"boundary differential batch {i}: expected {expected}, got {actual}"
            )


def check_line_format():
    text = """2
4
0 0
1 0
1 1
0 1
0
"""
    process = run_command(
        [str(CLI), "--output-format", "line"],
        input_text=text,
    )
    lines = [line.split() for line in process.stdout.strip().splitlines()]
    if lines != [["0", "4", "0", "1", "2", "3"], ["1", "0"]]:
        raise AssertionError(f"line format output mismatch: {lines}")


def check_native_tests():
    process = run_command([str(TESTS)], timeout=120)
    output = process.stdout.strip().splitlines()[-1]
    if "0 failures" not in output:
        raise AssertionError(f"native tests did not pass: {output}")
    return output


def check_performance_and_memory():
    benchmark_report = ARTIFACTS / "benchmark-report.json"
    if benchmark_report.exists():
        benchmark_report.unlink()
    run_command(
        [
            str(BENCH),
            "--scenario",
            "parabola",
            "--n",
            "20000",
            "--repeats",
            "5",
            "--report",
            str(benchmark_report),
        ],
        timeout=120,
    )
    benchmark = json.loads(benchmark_report.read_text())
    if not benchmark.get("passed") or benchmark["speedup_vs_incremental"] < 6.0:
        raise AssertionError(
            f"performance gate failed: speedup={benchmark.get('speedup_vs_incremental')}"
        )

    memory_report = ARTIFACTS / "memory-report.json"
    if memory_report.exists():
        memory_report.unlink()
    memory_n = os.environ.get("HULL_MEMORY_N", "10000000")
    run_command(
        [
            str(BENCH),
            "--mode",
            "memory",
            "--api",
            "indexed",
            "--n",
            memory_n,
            "--report",
            str(memory_report),
        ],
        timeout=180,
    )
    memory = json.loads(memory_report.read_text())
    if memory["rss_to_input_ratio"] >= 1.2:
        raise AssertionError(
            f"memory gate failed: ratio={memory['rss_to_input_ratio']}"
        )
    return benchmark, memory


def main():
    started = time.time()
    ARTIFACTS.mkdir(exist_ok=True)
    native_summary = check_native_tests()
    check_hand_cases()
    check_random_differential()
    check_line_format()
    benchmark, memory = check_performance_and_memory()

    report = {
        "passed": True,
        "elapsed_seconds": round(time.time() - started, 3),
        "native_tests": native_summary,
        "differential_batches": 240,
        "performance": {
            "scenario": benchmark["scenario"],
            "n": benchmark["n"],
            "fast_median_seconds": benchmark["fast_median_seconds"],
            "incremental_seconds": benchmark["incremental_seconds"],
            "speedup_vs_incremental": benchmark["speedup_vs_incremental"],
            "required_speedup": 6.0,
        },
        "memory": memory,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 - acceptance reports any failure
        print(f"acceptance failed: {error}", file=sys.stderr)
        raise SystemExit(1)
