"""Paired benchmark for the compressed and lossless worker chains.

Local encode/decode/update time is measured with ``perf_counter``.  The
cross-worker network stage uses an explicit bandwidth/latency model and the
actual frame byte counts.  Workers are treated as parallel senders, so the
network stage is the slowest worker's modeled transfer plus per-frame latency.
"""

from __future__ import annotations

import gc
import platform
import statistics
import time
from array import array
from dataclasses import asdict, dataclass
from typing import Any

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


def _sgd_update(parameters, offset, gradient, learning_rate):
    if NATIVE_AVAILABLE and native_sgd_update_offset is not None:
        native_sgd_update_offset(parameters, offset, gradient, learning_rate)
        return
    for local_index, value in enumerate(gradient):
        parameters[offset + local_index] -= learning_rate * value


def _apply_correction(parameters, offset, correction, learning_rate):
    if NATIVE_AVAILABLE and native_add_scaled_offset is not None:
        native_add_scaled_offset(parameters, offset, correction, -learning_rate)
        return
    for local_index, value in enumerate(correction):
        parameters[offset + local_index] -= learning_rate * value


@dataclass(frozen=True)
class BenchmarkConfig:
    parameters: int = 65536
    workers: int = 4
    steps: int = 40
    warmup_steps: int = 5
    repeats: int = 3
    learning_rate: float = 0.01
    seed: int = 20261211
    reconcile_every: int = 15
    block_size: int = 32
    bandwidth_mbps: float = 16.0
    latency_ms: float = 0.15


@dataclass(frozen=True)
class NetworkModel:
    bandwidth_mbps: float
    latency_ms: float

    @property
    def bandwidth_bytes_per_second(self) -> float:
        return self.bandwidth_mbps * 1_000_000.0 / 8.0

    def step_network_ms(
        self, worker_bytes: list[int], frame_counts: list[int]
    ) -> float:
        latency_seconds = self.latency_ms / 1000.0
        transfer_seconds = [
            byte_count / self.bandwidth_bytes_per_second
            + frame_count * latency_seconds
            for byte_count, frame_count in zip(worker_bytes, frame_counts)
        ]
        return max(transfer_seconds) * 1000.0


def _initial_parameters(parameter_count: int) -> array[float]:
    return array("d", (1.2 + 0.02 * (index % 17) for index in range(parameter_count)))


def _measure_mode(
    mode: str,
    config: BenchmarkConfig,
    network: NetworkModel,
) -> dict[str, Any]:
    scenario = GradientScenario(
        seed=config.seed,
        parameter_count=config.parameters,
        worker_count=config.workers,
    )
    bounds = shard_bounds(config.parameters, config.workers)
    samples: list[dict[str, float]] = []
    generation_samples: list[float] = []
    total_baseline_bytes = 0
    total_codec_bytes = 0

    gc.collect()
    gc.disable()
    try:
        for _repeat in range(config.repeats):
            parameters = _initial_parameters(config.parameters)
            sessions = [
                CodecSession(
                    worker_id=worker,
                    length=end - start,
                    reconcile_every=config.reconcile_every,
                    block_size=config.block_size,
                )
                for worker, (start, end) in enumerate(bounds)
            ]

            def process_baseline(
                guarded: array[float], step: int
            ) -> tuple[list[int], list[int]]:
                worker_bytes: list[int] = []
                frame_counts: list[int] = []
                for worker, (start, end) in enumerate(bounds):
                    shard = guarded[start:end]
                    frame = encode_frame(
                        worker,
                        step,
                        KIND_RAW,
                        shard.tobytes(),
                        seq=step * config.workers + worker,
                    )
                    decoded_frame = decode_frame(frame)
                    gradient = raw_float64_decode(decoded_frame.payload, end - start)
                    _sgd_update(
                        parameters, start, gradient, config.learning_rate
                    )
                    worker_bytes.append(len(frame))
                    frame_counts.append(1)
                return worker_bytes, frame_counts

            def process_codec(
                guarded: array[float], step: int
            ) -> tuple[list[int], list[int]]:
                worker_bytes: list[int] = []
                frame_counts: list[int] = []
                for worker, (start, end) in enumerate(bounds):
                    shard = guarded[start:end]
                    packet = sessions[worker].encode_step(shard, step)
                    main_frame = decode_frame(packet.main_frame)
                    gradient = decode_vector(
                        main_frame.payload,
                        end - start,
                        block_size=config.block_size,
                    )
                    _sgd_update(
                        parameters, start, gradient, config.learning_rate
                    )

                    if packet.correction_frame is not None:
                        correction_frame = decode_frame(packet.correction_frame)
                        correction = raw_float64_decode(
                            correction_frame.payload, end - start
                        )
                        _apply_correction(
                            parameters,
                            start,
                            correction,
                            config.learning_rate,
                        )

                    worker_bytes.append(packet.wire_bytes)
                    frame_counts.append(packet.frame_count)
                return worker_bytes, frame_counts

            process_function = (
                process_baseline if mode == "lossless" else process_codec
            )
            for step in range(1, config.warmup_steps + 1):
                raw = scenario.gradient(step)
                guarded, _report = NodeGuard.sanitize(raw)
                process_function(guarded, step)

            for step in range(
                config.warmup_steps + 1,
                config.warmup_steps + config.steps + 1,
            ):
                generation_started = time.perf_counter()
                raw = scenario.gradient(step)
                generation_ms = (time.perf_counter() - generation_started) * 1000.0
                generation_samples.append(generation_ms)

                started = time.perf_counter()
                guarded, _report = NodeGuard.sanitize(raw)
                worker_bytes, frame_counts = process_function(guarded, step)
                compute_ms = (time.perf_counter() - started) * 1000.0
                network_ms = network.step_network_ms(worker_bytes, frame_counts)
                samples.append(
                    {
                        "compute_ms": compute_ms,
                        "network_ms": network_ms,
                        "total_ms": compute_ms + network_ms,
                    }
                )
                if mode == "lossless":
                    total_baseline_bytes += sum(worker_bytes)
                else:
                    total_codec_bytes += sum(worker_bytes)
    finally:
        gc.enable()

    return {
        "compute_median_ms": statistics.median(sample["compute_ms"] for sample in samples),
        "gradient_generation_median_ms": statistics.median(generation_samples),
        "network_median_ms": statistics.median(sample["network_ms"] for sample in samples),
        "total_median_ms": statistics.median(sample["total_ms"] for sample in samples),
        "end_to_end_including_generation_median_ms": statistics.median(
            sample["compute_ms"] + sample["network_ms"] + generation
            for sample, generation in zip(samples, generation_samples)
        ),
        "total_p90_ms": statistics.quantiles(
            [sample["total_ms"] for sample in samples], n=10
        )[8],
        "samples": len(samples),
        "measured_wire_bytes": (
            total_baseline_bytes if mode == "lossless" else total_codec_bytes
        ),
    }


def run_benchmark(config: BenchmarkConfig | None = None, **overrides: Any) -> dict[str, Any]:
    cfg = config or BenchmarkConfig(**overrides)
    network = NetworkModel(cfg.bandwidth_mbps, cfg.latency_ms)
    lossless = _measure_mode("lossless", cfg, network)
    compressed = _measure_mode("compressed", cfg, network)

    payload_ratio = (
        compressed["measured_wire_bytes"] / lossless["measured_wire_bytes"]
    )
    payload_reduction = 1.0 - payload_ratio
    total_time_ratio = compressed["total_median_ms"] / lossless["total_median_ms"]
    end_to_end_ratio = (
        compressed["end_to_end_including_generation_median_ms"]
        / lossless["end_to_end_including_generation_median_ms"]
    )
    compute_time_ratio = (
        compressed["compute_median_ms"] / lossless["compute_median_ms"]
    )
    network_time_ratio = (
        compressed["network_median_ms"] / lossless["network_median_ms"]
    )

    latency_ms = cfg.latency_ms
    sensitivity = []
    for target_bandwidth in (1000.0, 100.0, 50.0, 25.0, 16.0, 10.0):
        lossless_network = (
            (lossless["network_median_ms"] - latency_ms)
            * cfg.bandwidth_mbps
            / target_bandwidth
            + latency_ms
        )
        compressed_network = (
            (compressed["network_median_ms"] - latency_ms)
            * cfg.bandwidth_mbps
            / target_bandwidth
            + latency_ms
        )
        lossless_total = lossless["compute_median_ms"] + lossless_network
        compressed_total = compressed["compute_median_ms"] + compressed_network
        sensitivity.append(
            {
                "bandwidth_mbps": target_bandwidth,
                "lossless_chain_total_ms_estimate": lossless_total,
                "compressed_chain_total_ms_estimate": compressed_total,
                "time_ratio_estimate": compressed_total / lossless_total,
                "meets_0_7_gate": compressed_total / lossless_total < 0.70,
            }
        )

    checks = {
        "payload_reduction_passed": payload_reduction >= 0.60,
        "total_step_time_ratio_passed": total_time_ratio < 0.70,
        "end_to_end_including_generation_passed": end_to_end_ratio < 0.70,
    }
    return {
        "config": asdict(cfg),
        "network_model": {
            "bandwidth_mbps": cfg.bandwidth_mbps,
            "latency_ms": cfg.latency_ms,
            "parallel_workers": cfg.workers,
            "formula": "max_worker(bytes / bandwidth + frames * latency)",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "lossless": lossless,
        "compressed": compressed,
        "comparison": {
            "payload_ratio_compressed_to_lossless": payload_ratio,
            "payload_reduction": payload_reduction,
            "total_step_time_ratio": total_time_ratio,
            "end_to_end_including_generation_time_ratio": end_to_end_ratio,
            "compute_time_ratio": compute_time_ratio,
            "network_time_ratio": network_time_ratio,
            "required_payload_reduction": 0.60,
            "required_max_total_time_ratio": 0.70,
            "checks": checks,
            "passed": all(checks.values()),
            "bandwidth_sensitivity": sensitivity,
        },
        "generated_at_unix": time.time(),
    }
