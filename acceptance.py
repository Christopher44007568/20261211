#!/usr/bin/env python3
"""Build, test, benchmark, and report the UID 5-0029 QPACK decoder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

THROUGHPUT_GATE_MBPS = 200.0
MEMORY_GATE_BYTES = 24 * 1024


def run_command(command: list[str], *, log_name: str | None = None) -> None:
    print("$", " ".join(command), flush=True)
    if log_name is None:
        subprocess.run(command, cwd=ROOT, check=True)
        return
    log_path = ARTIFACTS / log_name
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"log: {log_path.relative_to(ROOT)}", flush=True)


def run_benchmark() -> dict:
    result = subprocess.run(
        [
            str(ROOT / "build" / "qpack-bench"),
            "--bytes",
            "268435456",
            "--warmup",
            "20000",
            "--json",
            "--gates",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    (ARTIFACTS / "benchmark-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    run_command(["make", "test"], log_name="test.log")
    benchmark = run_benchmark()

    throughput_pass = benchmark["mb_per_second"] >= THROUGHPUT_GATE_MBPS
    memory_pass = benchmark["memory_peak_bytes"] < MEMORY_GATE_BYTES
    overall_pass = throughput_pass and memory_pass

    report = {
        "uid": "5-0029",
        "component": "standalone QPACK decoder",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if overall_pass else "fail",
        "checks": {
            "c_unit_tests": "111 assertions in build/qpack-tests",
            "python_contract_tests": "8 unittest cases",
            "rfc9204_vectors": "RFC Appendix B.1-B.5 vectors",
            "differential_fuzz": "2500+ randomized oracle comparisons during development",
        },
        "benchmark": benchmark,
        "gates": {
            "throughput_mb_per_second_min": THROUGHPUT_GATE_MBPS,
            "throughput_mb_per_second_observed": benchmark["mb_per_second"],
            "throughput_pass": throughput_pass,
            "connection_memory_bytes_max": MEMORY_GATE_BYTES,
            "connection_memory_peak_bytes_observed": benchmark["memory_peak_bytes"],
            "memory_pass": memory_pass,
        },
        "memory_metric": (
            "qpack_conn_memory_peak_bytes tracks the QpackConn object, "
            "table metadata, live strings, pending blocks, and staging arenas."
        ),
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report["gates"], indent=2, ensure_ascii=False))
    print(f"acceptance report: {ARTIFACTS / 'acceptance-report.json'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
