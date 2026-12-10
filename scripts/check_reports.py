#!/usr/bin/env python3
"""Validate the machine-readable reports produced by the C++ checks."""

from pathlib import Path
import json
import sys


ROOT = Path(__file__).resolve().parent.parent


def load(name: str) -> dict:
    path = ROOT / "artifacts" / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc


def main() -> int:
    acceptance = load("acceptance-report.json")
    asan = load("acceptance-asan.json")
    benchmark = load("benchmark-report.json")
    churn_log = (ROOT / "artifacts" / "logs" / "churn-check.log").read_text(
        encoding="utf-8"
    )

    if not acceptance.get("passed") or acceptance.get("failure_count") != 0:
        raise SystemExit("acceptance report did not pass")
    if not asan.get("passed") or asan.get("failure_count") != 0:
        raise SystemExit("ASan/UBSan acceptance report did not pass")
    if not benchmark.get("passed"):
        raise SystemExit("benchmark report did not pass")

    gates = benchmark.get("gates", {})
    required = (
        "median_throughput_5m_ops_s",
        "all_phase_p99_below_8us",
        "memory_payload128_ratio_below_1_3",
        "memory_payload256_ratio_below_1_3",
    )
    for name in required:
        if gates.get(name) is not True:
            raise SystemExit(f"benchmark gate {name} is not true")

    if "CHURN CHECK PASS" not in churn_log:
        raise SystemExit("long churn stress log did not pass")
    if "max_bytes=" not in churn_log or "initial_bytes=" not in churn_log:
        raise SystemExit("churn memory accounting is missing")

    median = benchmark["throughput"]["median_ops_per_s"]
    worst_p99 = max(
        stats["p99"] for stats in benchmark["latency_ns"].values()
    )
    memory_128 = benchmark["memory"]["payload128"]["ratio_to_payload"]
    print(
        "ARTIFACT GATE CHECK: PASS "
        f"(median={median:.0f} ops/s, worst_phase_p99={worst_p99} ns, "
        f"memory128_ratio={memory_128:.3f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
