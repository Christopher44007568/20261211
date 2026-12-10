#!/usr/bin/env python3
"""Run a small deterministic exposure-bias audit example."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exposure_audit import AuditConfig, AuditEvent, ExposureAuditor


def main() -> None:
    events = [
        AuditEvent(1, 0, True, 1.0, "e1", "r1", "item-a"),
        AuditEvent(1, 100, True, 0.0, "e2", "r2", "item-b"),
        AuditEvent(1, 200, False, 0.0, "e3", "r3", "item-c"),
        AuditEvent(2, 0, True, 1.0, "e4", "r4", "item-d"),
        AuditEvent(2, 100, False, 0.0, "e5", "r5", "item-e"),
    ]
    auditor = ExposureAuditor(AuditConfig(window_ms=1_000, slide_ms=500))
    auditor.update_many(events)
    report = auditor.report_window(0, 1_000)

    print(f"window status: {report.status}")
    print(f"raw CTR: {report.raw_metric:.6f}")
    print(f"IPS corrected metric: {report.ips_corrected_metric:.6f}")
    for position, item in sorted(report.positions.items()):
        print(
            f"position={position} status={item.status} "
            f"exposure_rate={item.observed_exposure_rate:.6f} "
            f"propensity_weight={item.propensity_weight:.6f}"
        )


if __name__ == "__main__":
    main()
