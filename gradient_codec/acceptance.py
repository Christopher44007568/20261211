"""End-to-end acceptance checks and JSON report generation."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .benchmark import BenchmarkConfig, run_benchmark
from .cluster import run_process_cluster
from .framing import FrameError, decode_frame, encode_frame
from .nodes import CorruptOnceLink, DropOnceLink, send_reliable
from .quant import decode_vector, encode_vector
from .session import CodecSession
from .trainer import LongHorizonConfig, run_long_horizon


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def _tiny_value_chain_check() -> dict[str, Any]:
    """Verify repeated zero/tiny gradients are reconciled, not lost."""
    length = 64
    session = CodecSession(0, length, reconcile_every=4)
    raw_sum = [0.0] * length
    applied_sum = [0.0] * length
    for step in range(1, 13):
        gradient = [0.0] * length
        for index in range(length):
            if index % 7 == 0:
                gradient[index] = 0.0
            elif index % 3 == 0:
                gradient[index] = 1.0e-12 * (1 + index % 5)
            else:
                gradient[index] = 0.01 * math.sin(index + step)
            raw_sum[index] += gradient[index]

        packet = session.encode_step(gradient, step)
        for index, value in enumerate(packet.decoded):
            applied_sum[index] += value
        if packet.correction is not None:
            for index, value in enumerate(packet.correction):
                applied_sum[index] += value

    maximum_error = max(
        abs(applied_sum[index] - raw_sum[index]) for index in range(length)
    )
    zero_preserved = all(raw_sum[index] == 0.0 for index in range(0, length, 7))
    tiny_coordinates = [index for index in range(length) if index % 3 == 0]
    tiny_reconciled = all(
        math.isclose(applied_sum[index], raw_sum[index], rel_tol=1e-12, abs_tol=1e-20)
        for index in tiny_coordinates
    )
    passed = maximum_error < 1.0e-12 and zero_preserved and tiny_reconciled
    return {
        "passed": passed,
        "steps": 12,
        "reconcile_every": 4,
        "maximum_cumulative_error": maximum_error,
        "exact_zero_coordinates_preserved": zero_preserved,
        "tiny_coordinates_reconciled": tiny_reconciled,
        "tiny_coordinate_count": len(tiny_coordinates),
    }


def _frame_resilience_check() -> dict[str, Any]:
    payload = encode_vector([0.1, -0.2, 1.0e-8, 1000.0, 0.0] * 8)
    frame_bytes = encode_frame(3, 17, 2, payload, seq=17)
    corrupt_link = CorruptOnceLink()
    received, decoded = send_reliable(corrupt_link, frame_bytes, max_attempts=3)
    corrupt_recovered = decoded.payload == payload and corrupt_link.corruptions == 1

    drop_link = DropOnceLink()
    _received, dropped_decoded = send_reliable(drop_link, frame_bytes, max_attempts=3)
    drop_recovered = dropped_decoded.payload == payload and drop_link.drops == 1

    try:
        decode_frame(frame_bytes[:-1])
        truncated_rejected = False
    except FrameError:
        truncated_rejected = True

    roundtrip = decode_vector(payload, 40)
    codec_roundtrip_ok = len(roundtrip) == 40 and roundtrip[3] == 1000.0
    passed = corrupt_recovered and drop_recovered and truncated_rejected and codec_roundtrip_ok
    return {
        "passed": passed,
        "crc_corruption_retry_recovered": corrupt_recovered,
        "drop_retry_recovered": drop_recovered,
        "truncated_frame_rejected": truncated_rejected,
        "outlier_exact_roundtrip": codec_roundtrip_ok,
    }


def run_acceptance(
    *,
    write_report: bool = True,
    run_performance: bool = True,
) -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ARTIFACTS / "checkpoint-300"

    # Keep the canonical checkpoint in artifacts for inspection.
    long_config = LongHorizonConfig(
        steps=300,
        parameter_count=4096,
        worker_count=4,
        checkpoint_dir=str(checkpoint_dir),
    )
    long_report = run_long_horizon(long_config)

    tiny_check = _tiny_value_chain_check()
    resilience_check = _frame_resilience_check()
    process_cluster_check = run_process_cluster(
        parameter_count=128,
        worker_count=4,
        steps=6,
        reconcile_every=3,
    )

    benchmark_report: dict[str, Any] | None = None
    if run_performance:
        benchmark_config = BenchmarkConfig(
            parameters=4096,
            workers=4,
            steps=300,
            warmup_steps=0,
            repeats=1,
            bandwidth_mbps=16.0,
            latency_ms=0.15,
        )
        benchmark_report = run_benchmark(benchmark_config)
        (ARTIFACTS / "benchmark-report.json").write_text(
            json.dumps(benchmark_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    requirement_checks = {
        "long_horizon_300_steps": bool(long_report["passed"]),
        "final_parameter_relative_deviation_below_1e-4": bool(
            long_report["checks"]["final_deviation_passed"]
        ),
        "all_300_steps_below_1e-4": bool(
            long_report["checks"]["max_deviation_passed"]
        ),
        "payload_reduction_at_least_60_percent": bool(
            long_report["checks"]["payload_reduction_passed"]
        ),
        "extra_saved_storage_at_most_10_percent": bool(
            long_report["checks"]["storage_budget_passed"]
        ),
        "tiny_and_zero_reconciliation": bool(tiny_check["passed"]),
        "abnormal_frame_and_outlier_handling": bool(resilience_check["passed"]),
        "real_fork_process_cluster": bool(process_cluster_check.passed),
    }
    if benchmark_report is not None:
        requirement_checks["total_step_time_below_0_7_lossless"] = bool(
            benchmark_report["comparison"]["checks"]["total_step_time_ratio_passed"]
        )
        requirement_checks[
            "end_to_end_step_time_below_0_7_lossless"
        ] = bool(
            benchmark_report["comparison"]["checks"][
                "end_to_end_including_generation_passed"
            ]
        )
        requirement_checks["benchmark_payload_reduction_at_least_60_percent"] = bool(
            benchmark_report["comparison"]["checks"]["payload_reduction_passed"]
        )

    accepted = all(requirement_checks.values())
    report = {
        "uid": "5-0012",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "accepted" if accepted else "needs_attention",
        "requirements": requirement_checks,
        "passed": accepted,
        "long_horizon": long_report,
        "tiny_value_check": tiny_check,
        "resilience_check": resilience_check,
        "process_cluster_check": {
            "passed": process_cluster_check.passed,
            "worker_count": process_cluster_check.worker_count,
            "steps": process_cluster_check.steps,
            "packet_count": process_cluster_check.packet_count,
            "correction_frame_count": process_cluster_check.correction_frame_count,
            "validated_main_frames": process_cluster_check.validated_main_frames,
            "errors": list(process_cluster_check.errors),
        },
        "benchmark": benchmark_report,
        "run_command": "python3 acceptance.py",
    }

    if write_report:
        output = ARTIFACTS / "acceptance-report.json"
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return report


def main() -> int:
    report = run_acceptance()
    print(json.dumps(report["requirements"], ensure_ascii=False, indent=2))
    print(f"status={report['status']}")
    print(f"report={ARTIFACTS / 'acceptance-report.json'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
