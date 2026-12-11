#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
python3 - "$root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
benchmark = json.loads((root / "artifacts" / "benchmark-report.json").read_text(encoding="utf-8"))
demo = json.loads((root / "artifacts" / "demo-report.json").read_text(encoding="utf-8"))

checks = {
    "benchmark_event_count": benchmark.get("event_count") == 2_000_000,
    "benchmark_throughput": float(benchmark.get("throughput_events_per_second", 0)) >= 2_000_000,
    "benchmark_all_applied": benchmark.get("applied_events") == 2_000_000,
    "demo_first_accuracy": demo.get("first_accuracy") == 0.75,
    "demo_rollback_accuracy": demo.get("rollback_accuracy") == 1.0,
    "demo_custom_metric_sum": demo.get("custom_metric_sum") == 800,
    "demo_recovery": demo.get("historical_snapshots_readable_after_delete") is True,
    "demo_late_frozen_rejected": demo.get("late_event_after_freeze_rejected") is True,
    "demo_duplicate_idempotent": demo.get("duplicate_event_not_reapplied") is True,
    "demo_two_versions_recovered": demo.get("recovered_versions") == [1, 2],
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} {name}")

print(f"benchmark_throughput_events_per_second={benchmark['throughput_events_per_second']:.0f}")
if not all(checks.values()):
    raise SystemExit(1)
PY
