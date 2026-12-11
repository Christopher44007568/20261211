#!/usr/bin/env python3
"""Run the deterministic 1.5M-transition throughput benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_transitions.benchmark import run_benchmark


def main() -> int:
    report = run_benchmark(transitions=1_500_000, state_count=64, rounds=5)
    output = Path("artifacts/benchmark-report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for scenario in report["scenarios"]:
        print(
            f"{scenario['scenario']}: median="
            f"{scenario['median_transitions_per_second']:.0f} transitions/s "
            f"best={scenario['best_transitions_per_second']:.0f} "
            f"edges={scenario['distinct_edge_count']}"
        )
    print("passed:", report["passed"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
