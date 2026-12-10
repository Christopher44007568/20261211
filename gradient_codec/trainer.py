"""Parallel long-horizon comparison between compressed and lossless chains."""

from __future__ import annotations

import math
from array import array
from dataclasses import asdict, dataclass
from typing import Any

from .checkpoint import checkpoint_extra_bytes, save_codec_checkpoint
from .framing import KIND_RAW, decode_frame, encode_frame
from .nodes import NodeGuard
from .quant import decode_vector, raw_float64_decode
from .scenario import GradientScenario, shard_bounds
from .session import CodecSession

try:  # pragma: no cover - optional C hot kernel
    from .native import (
        NATIVE_AVAILABLE,
        native_add_scaled_offset,
        native_sgd_update_offset,
    )
except Exception:  # pragma: no cover
    NATIVE_AVAILABLE = False
    native_add_scaled_offset = None  # type: ignore[assignment]
    native_sgd_update_offset = None  # type: ignore[assignment]


def _sgd_update(
    parameters: array[float],
    offset: int,
    gradient: array[float],
    learning_rate: float,
) -> None:
    if NATIVE_AVAILABLE and native_sgd_update_offset is not None:
        native_sgd_update_offset(parameters, offset, gradient, learning_rate)
        return
    for local_index, gradient_value in enumerate(gradient):
        parameters[offset + local_index] -= learning_rate * gradient_value


def _apply_correction(
    parameters: array[float],
    offset: int,
    correction: array[float],
    learning_rate: float,
) -> None:
    if NATIVE_AVAILABLE and native_add_scaled_offset is not None:
        native_add_scaled_offset(parameters, offset, correction, -learning_rate)
        return
    for local_index, correction_value in enumerate(correction):
        parameters[offset + local_index] -= learning_rate * correction_value


@dataclass(frozen=True)
class LongHorizonConfig:
    steps: int = 300
    parameter_count: int = 4096
    worker_count: int = 4
    learning_rate: float = 0.01
    seed: int = 20261211
    reconcile_every: int = 15
    block_size: int = 32
    tiny_threshold: float = 1.0e-5
    checkpoint_dir: str | None = None
    uid: str = "5-0012"


def _relative_parameter_deviation(
    compressed: array[float], reference: array[float]
) -> float:
    difference_squares = 0.0
    reference_squares = 0.0
    for index in range(len(reference)):
        difference = compressed[index] - reference[index]
        difference_squares += difference * difference
        reference_value = reference[index]
        reference_squares += reference_value * reference_value
    if reference_squares == 0.0:
        return math.sqrt(difference_squares)
    return math.sqrt(difference_squares) / math.sqrt(reference_squares)


def run_long_horizon(config: LongHorizonConfig | None = None, **overrides: Any) -> dict[str, Any]:
    """Run 300 deterministic steps and return all acceptance measurements."""
    cfg = config or LongHorizonConfig(**overrides)
    if cfg.steps < 1:
        raise ValueError("steps must be positive")
    if cfg.parameter_count <= 0:
        raise ValueError("parameter_count must be positive")
    if cfg.worker_count <= 0:
        raise ValueError("worker_count must be positive")
    if cfg.learning_rate < 0:
        raise ValueError("learning_rate must be non-negative")

    scenario = GradientScenario(
        seed=cfg.seed,
        parameter_count=cfg.parameter_count,
        worker_count=cfg.worker_count,
    )
    bounds = shard_bounds(cfg.parameter_count, cfg.worker_count)

    initial_parameters = array(
        "d",
        (
            1.20 + 0.15 * math.sin(0.011 * index + 0.37)
            for index in range(cfg.parameter_count)
        ),
    )
    reference_parameters = array("d", initial_parameters)
    compressed_parameters = array("d", initial_parameters)

    sessions = [
        CodecSession(
            worker_id=worker,
            length=end - start,
            reconcile_every=cfg.reconcile_every,
            block_size=cfg.block_size,
            tiny_threshold=cfg.tiny_threshold,
        )
        for worker, (start, end) in enumerate(bounds)
    ]

    deviation_series: list[float] = []
    reconciliation_deviations: list[float] = []
    baseline_bytes = 0
    codec_bytes = 0
    zero_observations = 0
    tiny_observations = 0
    subquantum_observations = 0
    non_finite_replacements = 0
    extreme_events = 0
    injected_events: list[dict[str, Any]] = []
    checkpoint_manifest: dict[str, object] | None = None
    checkpoint_extra = 0

    for step in range(1, cfg.steps + 1):
        raw_gradient = scenario.gradient(step)
        events = scenario.events_for_step(step)
        for event in events:
            injected_events.append(
                {
                    "step": event.step,
                    "worker": event.worker,
                    "kind": event.kind,
                    "indices": list(event.indices),
                    "detail": event.detail,
                }
            )
            if event.kind == "extreme_coordinates":
                extreme_events += len(event.indices)

        guarded_gradient, guard_report = NodeGuard.sanitize(raw_gradient)
        non_finite_replacements += guard_report.replacement_count

        for value in guarded_gradient:
            if value == 0.0:
                zero_observations += 1
            elif abs(value) <= 1.0e-4:
                tiny_observations += 1

        # Lossless reference chain: raw float64 frames, CRC validation and
        # the same coordinate-order SGD update.
        for worker, (start, end) in enumerate(bounds):
            shard = guarded_gradient[start:end]
            raw_payload = shard.tobytes()
            frame = encode_frame(
                worker,
                step,
                KIND_RAW,
                raw_payload,
                seq=step * cfg.worker_count + worker,
            )
            baseline_bytes += len(frame)
            decoded_frame = decode_frame(frame)
            reference_shard = raw_float64_decode(decoded_frame.payload, end - start)
            _sgd_update(
                reference_parameters, start, reference_shard, cfg.learning_rate
            )

        # Compressed chain: block codec, frame validation, decoded updates,
        # and interval correction in the same shard order.
        for worker, (start, end) in enumerate(bounds):
            shard = guarded_gradient[start:end]
            session = sessions[worker]
            packet = session.encode_step(shard, step)
            codec_bytes += packet.wire_bytes
            subquantum_observations += packet.subquantum_count

            main_frame = decode_frame(packet.main_frame)
            compressed_shard = decode_vector(
                main_frame.payload,
                end - start,
                block_size=cfg.block_size,
            )
            _sgd_update(
                compressed_parameters, start, compressed_shard, cfg.learning_rate
            )

            if packet.correction_frame is not None and packet.correction is not None:
                correction_frame = decode_frame(packet.correction_frame)
                correction = raw_float64_decode(correction_frame.payload, end - start)
                _apply_correction(
                    compressed_parameters,
                    start,
                    correction,
                    cfg.learning_rate,
                )

        deviation = _relative_parameter_deviation(
            compressed_parameters, reference_parameters
        )
        deviation_series.append(deviation)
        if step % cfg.reconcile_every == 0:
            reconciliation_deviations.append(deviation)

    if cfg.checkpoint_dir:
        checkpoint_manifest = save_codec_checkpoint(
            cfg.checkpoint_dir,
            uid=cfg.uid,
            step=cfg.steps,
            parameter_count=cfg.parameter_count,
            worker_count=cfg.worker_count,
            reconcile_every=cfg.reconcile_every,
            block_size=cfg.block_size,
            sessions=sessions,
            parameters=compressed_parameters,
        )
        checkpoint_extra = checkpoint_extra_bytes(cfg.checkpoint_dir)

    final_deviation = deviation_series[-1]
    max_deviation = max(deviation_series)
    max_reconciliation_deviation = max(reconciliation_deviations, default=0.0)
    payload_ratio = codec_bytes / baseline_bytes
    payload_reduction = 1.0 - payload_ratio
    parameter_bytes = cfg.parameter_count * 8
    ledger_bytes = sum(session.persistent_state_bytes() for session in sessions)
    runtime_feedback_bytes = sum(
        len(session.pending_error) * 8 for session in sessions
    )
    extra_storage_ratio = checkpoint_extra / parameter_bytes if checkpoint_extra else 0.0

    thresholds = {
        "final_relative_deviation": 0.0001,
        "max_relative_deviation": 0.0001,
        "payload_reduction": 0.60,
        "extra_saved_storage_ratio": 0.10,
    }
    checks = {
        "final_deviation_passed": final_deviation < thresholds["final_relative_deviation"],
        "max_deviation_passed": max_deviation < thresholds["max_relative_deviation"],
        "payload_reduction_passed": payload_reduction >= thresholds["payload_reduction"],
        "storage_budget_passed": (
            extra_storage_ratio <= thresholds["extra_saved_storage_ratio"]
            if cfg.checkpoint_dir
            else True
        ),
        "reconciliation_not_drifting": max_reconciliation_deviation < 1.0e-10,
    }

    return {
        "config": asdict(cfg),
        "thresholds": thresholds,
        "checks": checks,
        "passed": all(checks.values()),
        "metrics": {
            "steps": cfg.steps,
            "parameter_count": cfg.parameter_count,
            "worker_count": cfg.worker_count,
            "final_relative_deviation": final_deviation,
            "max_relative_deviation": max_deviation,
            "max_reconciliation_relative_deviation": max_reconciliation_deviation,
            "deviation_series": deviation_series,
            "deviation_at_steps": {
                str(step): deviation_series[step - 1]
                for step in (1, 10, 50, 100, 150, 200, 250, 299, 300)
                if step <= cfg.steps
            },
            "baseline_wire_bytes": baseline_bytes,
            "codec_wire_bytes": codec_bytes,
            "payload_ratio_codec_to_lossless": payload_ratio,
            "payload_reduction": payload_reduction,
            "zero_observations": zero_observations,
            "tiny_observations_le_1e-4": tiny_observations,
            "subquantum_observations": subquantum_observations,
            "non_finite_replacements": non_finite_replacements,
            "injected_extreme_coordinates": extreme_events,
            "injected_events": injected_events,
            "parameter_bytes_float64": parameter_bytes,
            "codec_ledger_bits_bytes": ledger_bytes,
            "runtime_pending_error_bytes_at_end": runtime_feedback_bytes,
            "checkpoint_extra_bytes": checkpoint_extra,
            "checkpoint_extra_ratio_to_parameter_bytes": extra_storage_ratio,
        },
        "checkpoint_manifest": checkpoint_manifest,
    }
