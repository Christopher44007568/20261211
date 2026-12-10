"""End-to-end acceptance gate for the intermediate-tensor relay."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import benchmark_throughput
from .codec import encode_float32
from .compression import preferred_sparse_profile, zstd_available
from .protocol import LinkDisconnected
from .recovery import IdempotentReceiver, RecoveryLedger
from .training import check_abnormal_numeric, check_world_size_numerics, run_payload_matrix
from .transport import FaultInjectingLink, build_frame, deliver_with_retry


TOLERANCE = 1.0e-6
PAYLOAD_REDUCTION_REQUIRED = 0.55
THROUGHPUT_SPEEDUP_REQUIRED = 1.2
RECORD_FRACTION_LIMIT = 0.15
RECOVERY_BATCHES = 5
RECOVERY_TENSOR_SHAPE = (4, 64, 16, 16)


def _recovery_tensor(world_size: int, batch_id: int, boundary_id: int) -> np.ndarray:
    rng = np.random.default_rng(
        10_000 + world_size * 1000 + batch_id * 37 + boundary_id * 7
    )
    mask = rng.random(RECOVERY_TENSOR_SHAPE) < 0.5
    values = rng.normal(loc=0.0, scale=1.0, size=RECOVERY_TENSOR_SHAPE).astype(
        np.float32
    )
    return np.where(mask, values, 0.0).astype(np.float32)


def check_empty_tensor_case() -> dict[str, Any]:
    """Transmit several empty layouts through the real frame/ledger path."""

    ledger = RecoveryLedger()
    receiver = IdempotentReceiver(ledger)
    link = FaultInjectingLink("empty-tensor-link", receiver)
    cases: list[dict[str, Any]] = []

    for case_index, shape in enumerate(((0,), (0, 16, 8, 8), (4, 0, 8))):
        tensor = np.zeros(shape, dtype=np.float32)
        payload = encode_float32(tensor, profile=preferred_sparse_profile())
        frame = build_frame("empty-tensor-session", case_index, 0, payload)
        received = deliver_with_retry(link, frame)
        exact_bits = np.array_equal(
            tensor.view(np.uint32),
            received.tensor.view(np.uint32),
        )
        cases.append(
            {
                "shape": list(shape),
                "payload_bytes": payload.encoded_bytes,
                "decoded_shape": list(received.tensor.shape),
                "exact_bits": bool(exact_bits),
                "committed_records": ledger.unique_count,
            }
        )
        link.receiver.release(frame.message_id)

    return {
        "cases": cases,
        "pass": all(
            case["exact_bits"]
            and tuple(case["decoded_shape"]) == tuple(case["shape"])
            for case in cases
        )
        and ledger.unique_count == len(cases),
    }


def run_recovery_matrix(output_dir: Path) -> dict[str, Any]:
    ledger = RecoveryLedger()
    per_node: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    for world_size in range(2, 9):
        session_id = f"acceptance-n{world_size}"
        receiver = IdempotentReceiver(ledger)
        links = [
            FaultInjectingLink(
                link_id=f"{session_id}-link-{boundary_id}",
                receiver=receiver,
            )
            for boundary_id in range(world_size - 1)
        ]

        expected_records = RECOVERY_BATCHES * (world_size - 1)
        duplicate_returns = 0
        exact_roundtrip = True

        for batch_id in range(RECOVERY_BATCHES):
            for boundary_id, link in enumerate(links):
                tensor = _recovery_tensor(world_size, batch_id, boundary_id)
                payload = encode_float32(tensor, profile="sparse-zlib")
                frame = build_frame(session_id, batch_id, boundary_id, payload)

                if batch_id == 2 and boundary_id == 0:
                    link.disconnect()
                    events.append(
                        {
                            "world_size": world_size,
                            "batch_id": batch_id,
                            "boundary_id": boundary_id,
                            "event": "disconnect",
                        }
                    )
                    try:
                        received = deliver_with_retry(link, frame)
                    except LinkDisconnected:
                        link.reconnect()
                        received = deliver_with_retry(link, frame)
                    # The disconnected first attempt raises before delivery;
                    # the reconnect path supplies the successful ReceivedTensor.

                elif batch_id == 3 and boundary_id == (world_size - 1) // 2:
                    link.schedule_ack_loss(frame.message_id)
                    events.append(
                        {
                            "world_size": world_size,
                            "batch_id": batch_id,
                            "boundary_id": boundary_id,
                            "event": "ack-loss-retry",
                        }
                    )
                    received = deliver_with_retry(link, frame)

                else:
                    received = deliver_with_retry(link, frame)

                duplicate_returns += int(received.duplicate)
                exact_roundtrip = exact_roundtrip and np.array_equal(
                    tensor.view(np.uint32),
                    received.tensor.view(np.uint32),
                )
                link.receiver.release(frame.message_id)

        session_records = ledger.records_for_session(session_id)
        record_bytes = ledger.record_bytes(session_id=session_id)
        max_tensor_bytes = int(np.prod(RECOVERY_TENSOR_SHAPE)) * 4
        record_fraction = record_bytes / max_tensor_bytes

        per_node.append(
            {
                "world_size": world_size,
                "batches": RECOVERY_BATCHES,
                "boundaries": world_size - 1,
                "expected_unique_records": expected_records,
                "committed_records": len(session_records),
                "duplicate_returns": duplicate_returns,
                "disconnect_count": sum(link.disconnect_count for link in links),
                "ack_loss_count": sum(link.ack_losses for link in links),
                "retransmit_bytes": sum(link.retransmit_bytes for link in links),
                "record_bytes": record_bytes,
                "largest_tensor_bytes": max_tensor_bytes,
                "record_fraction": record_fraction,
                "exact_roundtrip": exact_roundtrip,
                "pass": (
                    len(session_records) == expected_records
                    and len({record.message_id for record in session_records})
                    == expected_records
                    and duplicate_returns >= 1
                    and record_fraction < RECORD_FRACTION_LIMIT
                    and exact_roundtrip
                ),
            }
        )

    ledger_path = output_dir / "recovery-ledger.jsonl"
    ledger.write_jsonl(ledger_path)
    reloaded = RecoveryLedger.read_jsonl(ledger_path)

    recovery_pass = (
        all(item["pass"] for item in per_node)
        and ledger.unique_count == sum(item["expected_unique_records"] for item in per_node)
        and ledger.duplicate_count == len(per_node)
        and reloaded.unique_count == ledger.unique_count
    )

    return {
        "per_node": per_node,
        "events": events,
        "total_committed_records": ledger.unique_count,
        "total_duplicate_events": ledger.duplicate_count,
        "ledger_jsonl": str(ledger_path),
        "reloaded_records": reloaded.unique_count,
        "record_fraction_limit": RECORD_FRACTION_LIMIT,
        "pass": recovery_pass,
    }


def run_acceptance(output_dir: str | Path = "artifacts") -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        import torch

        torch.set_num_threads(1)
        torch_version = torch.__version__
    except ImportError:  # pragma: no cover - the project check script provides it
        torch_version = "unavailable"

    started = time.perf_counter()
    numeric_reports = [
        check_world_size_numerics(world_size) for world_size in range(2, 9)
    ]
    numeric_pass = all(report.pass_thresholds for report in numeric_reports)
    abnormal = check_abnormal_numeric()
    empty_tensor = check_empty_tensor_case()

    sparse_profile = preferred_sparse_profile()
    payload_matrix = run_payload_matrix(profile=sparse_profile)
    throughput = benchmark_throughput(repeats=3, profile=sparse_profile)
    recovery = run_recovery_matrix(output_path)

    numeric_max = max(
        max(
            report.tensor_max_relative,
            report.loss_max_relative,
            report.gradient_max_relative,
        )
        for report in numeric_reports
    )

    payload_pass = bool(
        payload_matrix["pass"]
        and throughput["payload_gate_pass"]
        and payload_matrix["payload_reduction"] >= PAYLOAD_REDUCTION_REQUIRED
    )
    throughput_pass = bool(throughput["throughput_gate_pass"])
    recovery_pass = bool(recovery["pass"])

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch_version,
            "zstd_native": zstd_available(),
            "codec_profile": sparse_profile,
        },
        "thresholds": {
            "max_relative_difference": TOLERANCE,
            "payload_reduction_min": PAYLOAD_REDUCTION_REQUIRED,
            "throughput_speedup_min": THROUGHPUT_SPEEDUP_REQUIRED,
            "retained_record_fraction_max": RECORD_FRACTION_LIMIT,
        },
        "numeric_matrix": [report.to_dict() for report in numeric_reports],
        "numeric_max_observed": numeric_max,
        "numeric_pass": numeric_pass,
        "abnormal_numeric": abnormal,
        "empty_tensor": empty_tensor,
        "payload_matrix": payload_matrix,
        "throughput": throughput,
        "recovery": recovery,
        "gates": {
            "numeric": numeric_pass and abnormal["pass"] and empty_tensor["pass"],
            "payload": payload_pass,
            "throughput": throughput_pass,
            "recovery_records": recovery_pass,
        },
    }
    report["all_pass"] = all(report["gates"].values())

    report_path = output_path / "acceptance-report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run_acceptance(Path("artifacts"))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print("\nACCEPTANCE GATES")
    for name, passed in report["gates"].items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")
    print(f"  all: {'PASS' if report['all_pass'] else 'FAIL'}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
