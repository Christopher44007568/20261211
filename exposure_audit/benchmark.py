from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from .model import AuditConfig, AuditEvent
from .stream import ExposureAuditor


def generate_events(
    count: int,
    positions: int = 64,
    span_ms: int = 3_600_000,
    seed: int = 50079,
) -> list[AuditEvent]:
    """Generate a deterministic high-cardinality event stream.

    The workload has complete binary labels for every exposed event, about
    80% exposure, and event IDs for exact idempotency.  A small deterministic
    LCG avoids Python's random generation cost and makes reports repeatable.
    """
    state = seed & 0xFFFFFFFF
    events: list[AuditEvent] = []
    for index in range(count):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        position = state % positions
        timestamp_ms = (index * span_ms) // count
        exposed = (state % 100) < 80
        clicked = exposed and (state % 11 == 0)
        events.append(
            AuditEvent(
                position=position,
                timestamp_ms=timestamp_ms,
                exposed=exposed,
                label=1.0 if clicked else 0.0 if exposed else None,
                event_id=index,
            )
        )
    return events


def run_benchmark(
    records: int = 2_000_000,
    positions: int = 64,
    repeats: int = 5,
    *,
    include_duplicate_replay: bool = True,
) -> dict[str, Any]:
    events = generate_events(records, positions=positions)
    replay = events[: max(1, records // 10)] if include_duplicate_replay else []
    workload = events + replay

    rates: list[float] = []
    update_times: list[float] = []
    last_summary: dict[str, int] | None = None

    for _ in range(repeats):
        auditor = ExposureAuditor(
            AuditConfig(window_ms=60_000, slide_ms=10_000, bucket_ms=10_000)
        )
        started = time.perf_counter()
        for event in workload:
            auditor.update(event)
        elapsed = time.perf_counter() - started
        update_times.append(elapsed)
        rates.append(len(workload) / elapsed)
        last_summary = auditor.state_summary()
        # Force the aggregation path to remain part of the measured workload.
        report = auditor.snapshot()
        if report.total_opportunities != len(events):
            raise RuntimeError("benchmark lost unique events")
        del auditor

    return {
        "records": records,
        "duplicate_replays": len(replay),
        "updates_per_round": len(workload),
        "positions": positions,
        "repeats": repeats,
        "rates_per_second": rates,
        "median_rate_per_second": statistics.median(rates),
        "minimum_rate_per_second": min(rates),
        "maximum_rate_per_second": max(rates),
        "median_update_seconds": statistics.median(update_times),
        "threshold_per_second": 2_000_000,
        "passed": statistics.median(rates) >= 2_000_000,
        "state_summary": last_summary,
        "generated_with": "deterministic LCG seed=50079",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark exposure auditor updates")
    parser.add_argument("--records", type=int, default=2_000_000)
    parser.add_argument("--positions", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(args.records, args.positions, args.repeats)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
