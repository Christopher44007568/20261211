#!/usr/bin/env python3
"""Build, unit-test, accept, example-run and benchmark Huber-one."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def run_step(name: str, command: list[str], log_name: str) -> dict[str, object]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    elapsed = time.time() - started
    log_path = ARTIFACTS / log_name
    log_path.write_text(completed.stdout, encoding="utf-8")
    result = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "log": str(log_path.relative_to(ROOT)),
        "output_tail": completed.stdout[-4000:],
    }
    print(f"[{name}] exit={completed.returncode} {elapsed:.1f}s log={log_path}")
    if completed.returncode != 0:
        print(completed.stdout[-4000:])
    return result


def main() -> int:
    started = time.time()
    steps = [
        run_step("build-native", [sys.executable, "build.py"], "build.log"),
        run_step(
            "unit-tests",
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            "unit-tests.log",
        ),
        run_step("acceptance", [sys.executable, "acceptance.py"], "acceptance-run.log"),
        run_step(
            "example",
            [sys.executable, "examples/quickstart.py"],
            "example.log",
        ),
        run_step("build-cpp-bench", ["make", "build", "build/huber_bench"], "cpp-bench-build.log"),
        run_step(
            "cpp-throughput",
            [
                str(ROOT / "build" / "huber_bench"),
                "--records",
                "2000000",
                "--shards",
                "8",
                "--repeats",
                "5",
                "--strict",
            ],
            "cpp-bench.log",
        ),
    ]

    cpp_median = None
    cpp_passed = None
    cpp_log = ARTIFACTS / "cpp-bench.log"
    if cpp_log.exists():
        for line in cpp_log.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "median_records_per_second" in payload:
                cpp_median = payload["median_records_per_second"]
                cpp_passed = payload["passed"]

    acceptance_report_path = ARTIFACTS / "acceptance-report.json"
    acceptance_report = None
    if acceptance_report_path.exists():
        acceptance_report = json.loads(
            acceptance_report_path.read_text(encoding="utf-8")
        )

    overall_pass = all(step["returncode"] == 0 for step in steps)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_pass": overall_pass,
        "elapsed_seconds": time.time() - started,
        "steps": [
            {key: value for key, value in step.items() if key != "output_tail"}
            for step in steps
        ],
        "cpp_benchmark": {
            "median_records_per_second": cpp_median,
            "passed_gate": cpp_passed,
        },
        "acceptance": {
            "checks_total": acceptance_report.get("checks_total")
            if acceptance_report
            else None,
            "checks_passed": acceptance_report.get("checks_passed")
            if acceptance_report
            else None,
            "overall_pass": acceptance_report.get("overall_pass")
            if acceptance_report
            else None,
            "python_median_records_per_second": (
                acceptance_report.get("performance", {}).get(
                    "median_records_per_second"
                )
                if acceptance_report
                else None
            ),
        },
    }
    report_path = ARTIFACTS / "run-all-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"run-all report: {report_path}")
    print(
        f"overall_pass={overall_pass}; acceptance="
        f"{report['acceptance']['checks_passed']}/"
        f"{report['acceptance']['checks_total']}; "
        f"python_median={report['acceptance']['python_median_records_per_second']}; "
        f"cpp_median={cpp_median}"
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
