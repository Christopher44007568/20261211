#!/usr/bin/env python3
"""End-to-end acceptance orchestrator for feature-drift-audit.

This script uses only the Python standard library. It builds the zero-dependency
Rust crate, runs the built-in acceptance and million-record benchmark, checks
the JSON gate reports, and runs the deterministic demo CLI three times to verify
byte-identical reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def cargo_environment() -> dict[str, str]:
    env = os.environ.copy()
    platform_home = ROOT.parents[1]
    rustup_home = platform_home / ".rustup"
    cargo_home = platform_home / ".cargo"
    if rustup_home.is_dir() and "RUSTUP_HOME" not in env:
        env["RUSTUP_HOME"] = str(rustup_home)
    if cargo_home.is_dir() and "CARGO_HOME" not in env:
        env["CARGO_HOME"] = str(cargo_home)
    return env


def cargo_executable(env: dict[str, str]) -> str:
    return shutil.which("cargo", path=env.get("PATH")) or "cargo"


def run_command(
    name: str,
    command: list[str],
    log_name: str,
    env: dict[str, str],
    timeout_seconds: int = 600,
) -> dict:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        return_code = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        return_code = 124
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\nCommand timed out after {timeout_seconds}s"
        timed_out = True
    elapsed = time.perf_counter() - started
    log_path = ARTIFACTS / log_name
    log_path.write_text(
        f"$ {' '.join(command)}\n\n[stdout]\n{stdout}\n\n[stderr]\n{stderr}\n",
        encoding="utf-8",
    )
    return {
        "name": name,
        "command": command,
        "returncode": return_code,
        "elapsed_seconds": round(elapsed, 3),
        "timed_out": timed_out,
        "log": str(log_path.relative_to(ROOT)),
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    env = cargo_environment()
    cargo = cargo_executable(env)
    steps: list[dict] = []
    gates: dict[str, object] = {}
    failures: list[str] = []

    build = run_command(
        "cargo-release-build",
        [cargo, "build", "--release"],
        "python-build.log",
        env,
    )
    steps.append(build)
    if build["returncode"] != 0:
        failures.append("release build failed")

    binary = ROOT / "target" / "release" / "drift-audit"
    if build["returncode"] == 0 and not binary.exists():
        failures.append(f"binary missing: {binary}")

    acceptance_path = ARTIFACTS / "acceptance-report.json"
    acceptance_run = run_command(
        "rust-acceptance",
        [str(binary), "acceptance", "--output", str(acceptance_path)],
        "python-acceptance.log",
        env,
    )
    steps.append(acceptance_run)
    if acceptance_run["returncode"] != 0:
        failures.append("Rust acceptance command returned non-zero")

    acceptance_report: dict | None = None
    if acceptance_path.exists():
        acceptance_report = load_json(acceptance_path)
        gates["acceptance"] = {
            "checks_total": acceptance_report.get("checks_total"),
            "checks_passed": acceptance_report.get("checks_passed"),
            "checks_failed": acceptance_report.get("checks_failed"),
            "overall_pass": acceptance_report.get("overall_pass"),
        }
        if not acceptance_report.get("overall_pass") or acceptance_report.get("checks_failed") != 0:
            failures.append("Rust acceptance report has failed checks")
    else:
        failures.append("acceptance-report.json was not written")

    benchmark_path = ARTIFACTS / "benchmark-report.json"
    benchmark_run = run_command(
        "million-record-benchmark",
        [
            str(binary),
            "benchmark",
            "--records",
            "1000000",
            "--dimension",
            "8",
            "--rounds",
            "5",
            "--output",
            str(benchmark_path),
        ],
        "python-benchmark.log",
        env,
    )
    steps.append(benchmark_run)
    if benchmark_run["returncode"] != 0:
        failures.append("benchmark command returned non-zero")

    benchmark_report: dict | None = None
    if benchmark_path.exists():
        benchmark_report = load_json(benchmark_path)
        gates["benchmark"] = {
            "median_records_per_second": benchmark_report.get("median_records_per_second"),
            "min_records_per_second": benchmark_report.get("min_records_per_second"),
            "memory_ratio_max": max(
                round(float(item["memory_ratio"]), 12)
                for item in benchmark_report.get("rounds", [])
            ),
            "throughput_passed": benchmark_report.get("throughput_passed"),
            "memory_passed": benchmark_report.get("memory_passed"),
            "passed": benchmark_report.get("passed"),
        }
        median_rps = float(benchmark_report.get("median_records_per_second", 0.0))
        if median_rps < 1_000_000:
            failures.append(f"median throughput {median_rps:.0f} below 1,000,000 records/s")
        if not benchmark_report.get("memory_passed"):
            failures.append("memory ratio gate failed")
        if not benchmark_report.get("passed"):
            failures.append("benchmark report did not pass")
    else:
        failures.append("benchmark-report.json was not written")

    determinism_hashes: dict[str, list[str]] = {}
    determinism_ok = True
    for run_index in range(1, 4):
        output_dir = ARTIFACTS / "determinism" / f"run-{run_index}"
        demo_run = run_command(
            f"demo-determinism-{run_index}",
            [str(binary), "demo", "--output-dir", str(output_dir)],
            f"python-demo-{run_index}.log",
            env,
            timeout_seconds=120,
        )
        steps.append(demo_run)
        if demo_run["returncode"] != 0:
            determinism_ok = False
            failures.append(f"demo determinism run {run_index} failed")
            continue
        for report_name in (
            "demo-stable-report.json",
            "demo-drift-report.json",
            "demo-rotated-scaled-report.json",
        ):
            report_path = output_dir / report_name
            if not report_path.exists():
                determinism_ok = False
                failures.append(f"missing determinism report {report_path}")
                continue
            determinism_hashes.setdefault(report_name, []).append(sha256_file(report_path))

    for report_name, hashes in determinism_hashes.items():
        if len(set(hashes)) != 1:
            determinism_ok = False
            failures.append(f"deterministic hashes differ for {report_name}: {hashes}")
    gates["determinism"] = {
        "runs": 3,
        "report_sha256": determinism_hashes,
        "identical": determinism_ok and len(determinism_hashes) == 3,
    }
    if not gates["determinism"]["identical"]:
        failures.append("three CLI demo runs were not byte-identical")

    report = {
        "uid": "5-0066",
        "package": "feature-drift-audit",
        "python": sys.version.split()[0],
        "cargo": cargo,
        "overall_pass": not failures,
        "failures": failures,
        "gates": gates,
        "steps": steps,
    }
    output_path = ARTIFACTS / "python-acceptance-report.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(gates, ensure_ascii=False, indent=2))
    print(f"\nPython acceptance report: {output_path.relative_to(ROOT)}")
    if failures:
        print("ACCEPTANCE FAILED:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("ACCEPTANCE PASSED: Rust checks, million-record benchmark, memory gate, and 3-run determinism.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
