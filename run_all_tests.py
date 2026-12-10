#!/usr/bin/env python3
"""One-command verification for the per-channel QAT feature.

Steps:
1. Build the optional fused C++ CPU kernel from source when needed.
2. Run the pytest regression suite.
3. Run the partition/resume contract checks and write JSON evidence.
4. Run the throughput/memory gate and write the benchmark report.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SITE_CANDIDATES = [
    Path("/home/hj/.local/lib/python3.12/site-packages"),
    Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
]
SITE_CANDIDATES.extend(
    Path(path) for path in glob.glob("/home/*/.local/lib/python3.*/site-packages")
)
for candidate in SITE_CANDIDATES:
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


def build_native_kernel() -> bool:
    library = ROOT / "qat_perchannel" / "_native" / "libqat_qat_kernel.so"
    if library.is_file():
        return True
    environment = os.environ.copy()
    python_path = [str(ROOT)] + [
        str(path) for path in SITE_CANDIDATES if path.is_dir()
    ]
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    completed = subprocess.run(
        [sys.executable, "-m", "qat_perchannel.build_native"],
        cwd=str(ROOT),
        env=environment,
        check=False,
    )
    return completed.returncode == 0 and library.is_file()


def run_pytest() -> int:
    import pytest

    arguments = [
        str(ROOT / "tests"),
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        f"--junitxml={ARTIFACTS / 'pytest-junit.xml'}",
    ]
    return int(pytest.main(arguments))


def main() -> int:
    native_built = build_native_kernel()
    print(f"[run-all] native kernel available: {native_built}")

    test_code = run_pytest()
    print(f"[run-all] pytest exit code: {test_code}")

    from qat_perchannel.acceptance import run_contract_checks
    from qat_perchannel.benchmark import BenchmarkConfig, render_report, run_benchmark

    contract = run_contract_checks(ARTIFACTS / "contract-report.json")
    print("[run-all] contract report:")
    print(json.dumps(contract, ensure_ascii=False, indent=2))

    benchmark = run_benchmark(BenchmarkConfig())
    (ARTIFACTS / "benchmark-report.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(render_report(benchmark))

    report = {
        "schema": "qat-perchannel-run-all/1",
        "native_kernel_built": native_built,
        "pytest_exit_code": test_code,
        "tests_passed": test_code == 0,
        "contract_passed": bool(contract["passed"]),
        "benchmark_passed": bool(benchmark["passed"]),
        "artifacts": {
            "pytest_junit": str(ARTIFACTS / "pytest-junit.xml"),
            "contract": str(ARTIFACTS / "contract-report.json"),
            "benchmark": str(ARTIFACTS / "benchmark-report.json"),
        },
    }
    report["passed"] = (
        report["tests_passed"]
        and report["contract_passed"]
        and report["benchmark_passed"]
    )
    (ARTIFACTS / "run-all-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[run-all] summary:")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if not report["passed"]:
        print("[run-all] CHECKS FAILED", file=sys.stderr)
        return 1
    print("[run-all] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
