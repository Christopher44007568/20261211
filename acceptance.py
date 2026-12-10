#!/usr/bin/env python3
"""Deterministic acceptance gate for exposure-audit.

Run with ``python3 acceptance.py``.  The script has no third-party dependency.
It compares the streaming component against the Decimal batch reference on
fixed-seed randomized windows and hard boundary cases, then runs the required
2,000,000-update throughput gate.  A JSON report is written to
``artifacts/acceptance-report.json``.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from exposure_audit import AuditConfig, AuditEvent, ExposureAuditor  # noqa: E402
from exposure_audit.benchmark import run_benchmark  # noqa: E402
from exposure_audit.reference import reference_window  # noqa: E402
from exposure_audit.stream import sliding_window_starts  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"


class AcceptanceGate:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, detail: Any = "") -> None:
        record = {"name": name, "passed": bool(condition), "detail": detail}
        self.checks.append(record)
        if not condition:
            self.failures.append(f"{name}: {detail}")

    def close(self, actual: float | None, expected: Any, tolerance: float = 1e-10) -> bool:
        if expected is None:
            return actual is None
        if actual is None or not math.isfinite(actual):
            return False
        expected_float = float(expected)
        return math.isclose(actual, expected_float, rel_tol=tolerance, abs_tol=1e-11)

    def compare_window(self, stream, reference, case_name: str) -> list[str]:
        mismatches: list[str] = []
        if stream.status != reference.status:
            mismatches.append(f"status stream={stream.status} reference={reference.status}")
        for field_name in (
            "total_opportunities",
            "total_exposures",
            "total_labeled_exposures",
            "total_missing_labels",
            "duplicate_events",
            "ignored_unexposed_labels",
        ):
            actual = getattr(stream, field_name)
            expected = getattr(reference, field_name)
            if actual != expected:
                mismatches.append(f"{field_name}: stream={actual} reference={expected}")
        if not self.close(stream.raw_metric, reference.raw_metric):
            mismatches.append(f"raw_metric {stream.raw_metric} != {reference.raw_metric}")
        if not self.close(stream.ips_corrected_metric, reference.ips_corrected_metric):
            mismatches.append(
                f"ips {stream.ips_corrected_metric} != {reference.ips_corrected_metric}"
            )
        if not self.close(
            stream.self_normalized_ips_metric,
            reference.self_normalized_ips_metric,
        ):
            mismatches.append(
                "self-normalized IPS "
                f"{stream.self_normalized_ips_metric} != {reference.self_normalized_ips_metric}"
            )

        stream_positions = stream.positions
        reference_positions = reference.positions
        if set(stream_positions) != set(reference_positions):
            mismatches.append(
                f"positions stream={sorted(stream_positions)} reference={sorted(reference_positions)}"
            )
            return mismatches

        for position, expected_position in reference_positions.items():
            actual_position = stream_positions[position]
            prefix = f"position={position}"
            if actual_position.status != expected_position.status:
                mismatches.append(
                    f"{prefix} status {actual_position.status} != {expected_position.status}"
                )
            for field_name in (
                "opportunities",
                "exposures",
                "labeled_exposures",
                "missing_labels",
            ):
                if getattr(actual_position, field_name) != getattr(expected_position, field_name):
                    mismatches.append(
                        f"{prefix} {field_name} "
                        f"{getattr(actual_position, field_name)} != {getattr(expected_position, field_name)}"
                    )
            for field_name in (
                "observed_exposure_rate",
                "propensity",
                "propensity_weight",
                "raw_metric",
                "weighted_positive_sum",
                "weighted_exposure_sum",
            ):
                if not self.close(
                    getattr(actual_position, field_name),
                    getattr(expected_position, field_name),
                    tolerance=1e-9,
                ):
                    mismatches.append(
                        f"{prefix} {field_name} "
                        f"{getattr(actual_position, field_name)!r} != "
                        f"{getattr(expected_position, field_name)!r}"
                    )
        return mismatches

    def randomized_parity(self) -> None:
        rng = random.Random(500790079)
        for case_index in range(160):
            window_ms = rng.choice([10_000, 20_000, 30_000])
            slide_ms = rng.choice([5_000, 10_000])
            if slide_ms > window_ms:
                slide_ms = window_ms // 2
            bucket_ms = math.gcd(window_ms, slide_ms)
            position_count = rng.randint(1, 8)
            weight_source = rng.choice(["estimated", "estimated", "propensity", "weight"])
            propensities: dict[int, float] = {}
            weights: dict[int, float] = {}
            for position in range(position_count):
                if rng.random() < 0.25:
                    propensities[position] = 0.0
                else:
                    propensities[position] = rng.uniform(0.05, 1.0)
                if rng.random() < 0.25:
                    weights[position] = 0.0
                else:
                    weights[position] = rng.choice([0.25, 0.5, 1.0, 1.5, 2.0, 4.0])

            require_labels = rng.random() < 0.85
            config = AuditConfig(
                window_ms=window_ms,
                slide_ms=slide_ms,
                bucket_ms=bucket_ms,
                weight_source=weight_source,
                propensities=propensities if weight_source == "propensity" else {},
                weights=weights if weight_source == "weight" else {},
                require_complete_labels=require_labels,
            )

            event_count = rng.randint(20, 260)
            events: list[AuditEvent] = []
            for index in range(event_count):
                position = rng.randrange(position_count)
                timestamp = rng.randrange(0, 45_000)
                exposed = rng.random() < rng.uniform(0.45, 0.95)
                if not exposed:
                    label = 0.0 if rng.random() < 0.8 else None
                elif rng.random() < 0.12 and not require_labels:
                    label = None
                else:
                    label = float(rng.randint(0, 1))
                events.append(
                    AuditEvent(
                        position=position,
                        timestamp_ms=timestamp,
                        exposed=exposed,
                        label=label,
                        event_id=f"case-{case_index}-event-{index}",
                        request_id=f"request-{index // 5}",
                        item_id=f"item-{index % 17}",
                    )
                )

            # Repeat a deterministic subset to exercise idempotency.
            events.extend(events[: rng.randint(0, min(20, len(events)))])
            rng.shuffle(events)

            auditor = ExposureAuditor(config)
            auditor.update_many(events)
            timestamps = [event.timestamp_ms for event in events]
            starts = sliding_window_starts(min(timestamps), max(timestamps), window_ms, slide_ms)
            case_mismatches: list[str] = []
            for start in starts:
                stream_report = auditor.report_window(start, window_ms)
                reference_report = reference_window(events, start, start + window_ms, config)
                case_mismatches.extend(
                    self.compare_window(stream_report, reference_report, f"case-{case_index}")
                )
            self.check(
                f"random-parity-case-{case_index:03d}",
                not case_mismatches,
                case_mismatches[:8] or f"windows={len(starts)} events={len(events)}",
            )

    def hard_requirements(self) -> None:
        # The canonical numerical contract.
        events = [
            AuditEvent(1, 0, True, 1.0, "a1", "r1", "i1"),
            AuditEvent(1, 100, True, 0.0, "a2", "r2", "i2"),
            AuditEvent(1, 200, False, 0.0, "a3", "r3", "i3"),
            AuditEvent(2, 0, True, 1.0, "b1", "r4", "i4"),
            AuditEvent(2, 100, False, 0.0, "b2", "r5", "i5"),
        ]
        config = AuditConfig(window_ms=1_000, slide_ms=500)
        auditor = ExposureAuditor(config)
        auditor.update_many(events + [events[0]])
        report = auditor.report_window(0, 1_000)
        self.check("canonical-ips-value", self.close(report.ips_corrected_metric, 0.7), report.ips_corrected_metric)
        self.check("canonical-duplicate-not-reweighted", auditor.duplicate_events == 1, auditor.state_summary())
        self.check("unexposed-label-ignored", report.ignored_unexposed_labels == 2, report.ignored_unexposed_labels)

        empty = ExposureAuditor(AuditConfig(window_ms=1_000))
        empty.update(AuditEvent(1, 0, False, 0.0, "empty-1"))
        empty_report = empty.report_window(0, 1_000)
        self.check(
            "empty-exposure-status",
            empty_report.positions[1].status == "empty_exposure"
            and empty_report.positions[1].propensity_weight is None
            and empty_report.status == "empty_exposure",
            empty_report.to_dict(),
        )

        zero = ExposureAuditor(
            AuditConfig(window_ms=1_000, weight_source="weight", weights={1: 0.0})
        )
        zero.update(AuditEvent(1, 0, True, 1.0, "zero-1"))
        zero_report = zero.report_window(0, 1_000)
        self.check(
            "zero-weight-status-distinct",
            zero_report.positions[1].status == "zero_propensity_weight"
            and zero_report.positions[1].propensity_weight == 0.0
            and zero_report.status == "zero_propensity_weight",
            zero_report.to_dict(),
        )

        # Reproducibility: identical deterministic input gives identical JSON.
        deterministic = [
            AuditEvent(index % 6, index * 37, index % 4 != 0, float(index % 2), index)
            for index in range(300)
        ]
        first = ExposureAuditor(AuditConfig(window_ms=100_000, slide_ms=10_000))
        first.update_many(deterministic)
        second = ExposureAuditor(AuditConfig(window_ms=100_000, slide_ms=10_000))
        second.update_many(list(reversed(deterministic)))
        self.check(
            "deterministic-report-json",
            json.dumps(first.snapshot().to_dict(), sort_keys=True)
            == json.dumps(second.snapshot().to_dict(), sort_keys=True),
        )

    def performance_gate(self) -> dict[str, Any]:
        benchmark = run_benchmark(records=2_000_000, positions=64, repeats=5)
        self.check(
            "throughput-median-at-least-2m-updates-per-second",
            bool(benchmark["passed"]),
            {
                "median_rate": benchmark["median_rate_per_second"],
                "rates": benchmark["rates_per_second"],
                "updates_per_round": benchmark["updates_per_round"],
            },
        )
        self.check(
            "state-keyed-by-active-positions",
            benchmark["state_summary"]["active_positions"] == 64,
            benchmark["state_summary"],
        )
        return benchmark

    def run(self) -> int:
        self.hard_requirements()
        self.randomized_parity()
        benchmark = self.performance_gate()
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        report = {
            "uid": "5-0079",
            "component": "exposure-audit",
            "check_count": len(self.checks),
            "passed_count": sum(1 for check in self.checks if check["passed"]),
            "failed_count": len(self.failures),
            "passed": not self.failures,
            "failures": self.failures,
            "checks": self.checks,
            "benchmark": benchmark,
        }
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Acceptance checks: {report['passed_count']}/{report['check_count']} passed")
        if self.failures:
            print("Failures:")
            for failure in self.failures:
                print(f"- {failure}")
            print(f"Report written to {REPORT_PATH}")
            return 1
        print(
            "Throughput median "
            f"{benchmark['median_rate_per_second']:,.0f} updates/s "
            f"(threshold {benchmark['threshold_per_second']:,})"
        )
        print(f"Report written to {REPORT_PATH}")
        return 0


if __name__ == "__main__":
    raise SystemExit(AcceptanceGate().run())
