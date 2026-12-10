#!/usr/bin/env python3
"""Aggregate text_rope acceptance logs and benchmark JSON into one report."""

import json
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def read_text(name: str) -> str:
    path = ARTIFACTS / name
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def log_pass(name: str, required_markers: list[str],
             forbidden_markers: list[str]) -> dict:
    text = read_text(name)
    missing = [marker for marker in required_markers if marker not in text]
    forbidden = [marker for marker in forbidden_markers if marker in text]
    passed = not missing and not forbidden
    return {
        "passed": passed,
        "log": f"artifacts/{name}",
        "missing_markers": missing,
        "forbidden_markers": forbidden,
        "tail": text.strip().splitlines()[-8:],
    }


def benchmark_summary(name: str) -> dict:
    path = ARTIFACTS / name
    if not path.exists():
        return {"passed": False, "missing": str(path)}
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)
    timing = report["timing_us"]
    memory = report["memory"]
    return {
        "passed": bool(report.get("gates", {}).get("all_pass")),
        "json": f"artifacts/{name}",
        "workload": report.get("workload", {}),
        "concat_append_p99_us": timing["concat_append"]["p99"],
        "concat_halves_p99_us": timing["concat_halves"]["p99"],
        "slice_random_p99_us": timing["slice_random"]["p99"],
        "slice_empty_p99_us": timing["slice_empty"]["p99"],
        "memory_ratio": memory["ratio"],
        "memory_allocated_bytes": memory["allocated_bytes"],
        "input_text_bytes": memory["input_text_bytes"],
    }


def main() -> int:
    checks = {
        "correctness": log_pass(
            "test.log",
            ["All rope tests passed"],
            ["FAIL:", "ROPE TESTS FAILED"],
        ),
        "asan_ubsan": log_pass(
            "test-asan.log",
            ["All rope tests passed"],
            ["ERROR: AddressSanitizer", "runtime error:", "LeakSanitizer"],
        ),
        "thread_sanitizer": log_pass(
            "test-tsan.log",
            ["All rope tests passed"],
            ["WARNING: ThreadSanitizer", "ThreadSanitizer:", "FATAL:"],
        ),
        "benchmark_default": benchmark_summary("benchmark-default.json"),
        "benchmark_block256": benchmark_summary("benchmark-block256.json"),
    }

    status = "pass" if all(check["passed"] for check in checks.values()) else "fail"
    report = {
        "component": "text_rope",
        "status": status,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "requirements": {
            "p99_limit_us": 30.0,
            "memory_ratio_limit": 1.5,
            "concurrency": "16 readers/workers and TSAN",
        },
        "checks": checks,
    }
    output = ARTIFACTS / "acceptance-report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"Acceptance report: {output} -> {status}")
    if status != "pass":
        for name, check in checks.items():
            if not check.get("passed", False):
                print(f"FAILED CHECK: {name}: {check}")
        return 1

    default = checks["benchmark_default"]
    print(
        "Default 8 MiB gate: "
        f"concat_p99=max({default['concat_append_p99_us']}, "
        f"{default['concat_halves_p99_us']})us "
        f"slice_p99=max({default['slice_random_p99_us']}, "
        f"{default['slice_empty_p99_us']})us "
        f"memory_ratio={default['memory_ratio']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
