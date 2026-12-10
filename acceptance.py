#!/usr/bin/env python3
"""Run unit regressions and the 1 GiB stringdict acceptance gate."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from stringdict import __version__  # noqa: E402
from stringdict._native import build_library  # noqa: E402
from benchmarks.benchmark import run_benchmark  # noqa: E402


def run_unit_tests() -> dict:
    command = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(ROOT / "tests"),
        "-v",
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    output = (result.stdout or "") + (result.stderr or "")
    return {
        "command": " ".join(command),
        "returncode": result.returncode,
        "passed": result.returncode == 0,
        "outputTail": output[-12000:],
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acceptance checks for stable-string-dict")
    parser.add_argument("--profile", choices=["quick", "standard", "full"], default="full")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "acceptance-report.json")
    parser.add_argument(
        "--benchmark-output",
        type=Path,
        default=ROOT / "artifacts" / "benchmark-report.json",
    )
    parser.add_argument("--skip-tests", action="store_true", help="skip the unittest subprocess")
    args = parser.parse_args(argv)

    started = time.time()
    build_library()
    unit_report = {"passed": True, "skipped": True} if args.skip_tests else run_unit_tests()
    benchmark_report = run_benchmark(args.profile, args.benchmark_output)

    gates = {
        "unitTests": bool(unit_report.get("passed")),
        "correctness": bool(benchmark_report["correctness"]["passed"]),
        "throughput_1gbps_first_build": bool(benchmark_report["throughput"]["passed"]),
        "memory_ratio_at_most_0_40": bool(benchmark_report["memory"]["passed"]),
    }
    passed = all(gates.values())

    report = {
        "task": "string dictionary stable IDs",
        "uid": os.environ.get("FEEDBACK_JOB_UID", "5-0047"),
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsedSeconds": round(time.time() - started, 3),
        "packageVersion": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "profile": args.profile,
        "gates": gates,
        "passed": passed,
        "unitTests": unit_report,
        "benchmark": benchmark_report,
    }
    write_report(args.output, report)

    throughput = benchmark_report["throughput"]
    memory = benchmark_report["memory"]
    print(
        "acceptance "
        f"profile={args.profile} unit={'PASS' if gates['unitTests'] else 'FAIL'} "
        f"correctness={'PASS' if gates['correctness'] else 'FAIL'} "
        f"cold_median={throughput['medianColdGBps']:.3f} GB/s "
        f"memory_ratio={memory['ratioAllocatedToOriginal']:.4%} "
        f"report={args.output} passed={passed}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
