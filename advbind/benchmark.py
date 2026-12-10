"""Steady-state throughput and per-worker memory gates."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch

from .model import ModelSpec, make_dataset
from .trainer import TrainingConfig, TrainingEngine

REQUIRED_THROUGHPUT_RATIO = 0.75
REQUIRED_MEMORY_RATIO = 1.15


@dataclass(frozen=True)
class BenchmarkWorkload:
    sample_count: int = 512
    input_dim: int = 64
    hidden_dim: int = 128
    num_classes: int = 10
    epsilon: float = 0.05
    learning_rate: float = 0.02
    microbatch_size: int = 64
    seed: int = 20261211
    warmup_steps: int = 3
    measured_steps: int = 10
    repeats: int = 3
    backend: str = "thread"

    def model_spec(self) -> ModelSpec:
        return ModelSpec(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            dtype="float64",
            init_seed=self.seed + 1009,
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _benchmark_mode(
    mode: str,
    worker_count: int,
    workload: BenchmarkWorkload,
) -> dict[str, Any]:
    if mode not in {"normal", "adversarial"}:
        raise ValueError(f"unknown benchmark mode {mode!r}")
    algorithm = "normal" if mode == "normal" else "reuse_fgsm"
    config = TrainingConfig(
        seed=workload.seed,
        sample_count=workload.sample_count,
        input_dim=workload.input_dim,
        hidden_dim=workload.hidden_dim,
        num_classes=workload.num_classes,
        epsilon=workload.epsilon,
        steps=workload.warmup_steps + workload.measured_steps * workload.repeats,
        workers=worker_count,
        microbatch_size=workload.microbatch_size,
        learning_rate=workload.learning_rate,
        algorithm=algorithm,
        dtype="float64",
        backend=workload.backend,
        run_id=f"bench-{mode}-w{worker_count}",
        verify_digests=False,
    )

    dataset = make_dataset(
        workload.sample_count,
        workload.model_spec(),
        seed=workload.seed,
    )
    torch.set_num_threads(1)

    pool_started = time.perf_counter()
    step_times: list[float] = []
    repeat_throughputs: list[float] = []
    max_rss_kib = 0
    max_cuda_bytes: int | None = None
    binding_ok = True

    with TrainingEngine(config, dataset=dataset, keep_history=False) as engine:
        pool_startup_seconds = time.perf_counter() - pool_started

        for _ in range(workload.warmup_steps):
            record = engine.run_step()
            binding_ok = binding_ok and record["binding_audit"]["ok"]
            max_rss_kib = max(
                max_rss_kib,
                max(summary["peak_rss_kib"] for summary in record["worker_summaries"]),
            )

        for _repeat in range(workload.repeats):
            repeat_start = time.perf_counter()
            repeat_step_times: list[float] = []
            for _ in range(workload.measured_steps):
                record = engine.run_step()
                binding_ok = binding_ok and record["binding_audit"]["ok"]
                step_seconds = float(record["step_seconds"])
                step_times.append(step_seconds)
                repeat_step_times.append(step_seconds)
                max_rss_kib = max(
                    max_rss_kib,
                    max(summary["peak_rss_kib"] for summary in record["worker_summaries"]),
                )
                for summary in record["worker_summaries"]:
                    if summary["cuda_peak_bytes"] is not None:
                        max_cuda_bytes = max(
                            max_cuda_bytes or 0,
                            int(summary["cuda_peak_bytes"]),
                        )
            repeat_wall = time.perf_counter() - repeat_start
            repeat_throughputs.append(
                workload.sample_count
                * workload.measured_steps
                / max(repeat_wall, 1.0e-12)
                * 3600.0
            )

    total_measured_seconds = sum(step_times)
    samples_completed = workload.sample_count * len(step_times)
    samples_per_hour = samples_completed / max(total_measured_seconds, 1.0e-12) * 3600.0

    return {
        "mode": mode,
        "algorithm": algorithm,
        "workers": worker_count,
        "binding_ok": bool(binding_ok),
        "pool_startup_seconds": pool_startup_seconds,
        "measured_steps": len(step_times),
        "warmup_steps": workload.warmup_steps,
        "repeat_count": workload.repeats,
        "step_seconds_median": statistics.median(step_times),
        "step_seconds_min": min(step_times),
        "step_seconds_max": max(step_times),
        "total_measured_seconds": total_measured_seconds,
        "samples_completed": samples_completed,
        "samples_per_hour": samples_per_hour,
        "repeat_samples_per_hour": repeat_throughputs,
        "repeat_samples_per_hour_median": statistics.median(repeat_throughputs),
        "max_worker_peak_rss_kib": int(max_rss_kib),
        "max_worker_cuda_peak_bytes": max_cuda_bytes,
        "memory_metric": "worker process VmHWM/ru_maxrss KiB"
        if max_cuda_bytes is None
        else "torch.cuda.max_memory_allocated bytes per worker",
    }


def run_benchmark(
    worker_counts: tuple[int, ...] = (2, 4, 8),
    workload: BenchmarkWorkload | None = None,
) -> dict[str, Any]:
    workload = workload or BenchmarkWorkload()
    by_worker: dict[str, Any] = {}
    all_gates: list[dict[str, Any]] = []

    for worker_count in worker_counts:
        normal = _benchmark_mode("normal", worker_count, workload)
        adversarial = _benchmark_mode("adversarial", worker_count, workload)
        throughput_ratio = adversarial["samples_per_hour"] / normal["samples_per_hour"]
        memory_ratio = (
            adversarial["max_worker_peak_rss_kib"] / normal["max_worker_peak_rss_kib"]
        )
        cuda_memory_ratio = None
        if (
            adversarial["max_worker_cuda_peak_bytes"] is not None
            and normal["max_worker_cuda_peak_bytes"]
        ):
            cuda_memory_ratio = (
                adversarial["max_worker_cuda_peak_bytes"]
                / normal["max_worker_cuda_peak_bytes"]
            )

        throughput_passed = throughput_ratio >= REQUIRED_THROUGHPUT_RATIO
        memory_passed = memory_ratio <= REQUIRED_MEMORY_RATIO
        binding_passed = normal["binding_ok"] and adversarial["binding_ok"]
        gate = {
            "workers": worker_count,
            "normal_samples_per_hour": normal["samples_per_hour"],
            "adversarial_samples_per_hour": adversarial["samples_per_hour"],
            "throughput_ratio": throughput_ratio,
            "required_throughput_ratio": REQUIRED_THROUGHPUT_RATIO,
            "throughput_passed": throughput_passed,
            "normal_max_worker_rss_kib": normal["max_worker_peak_rss_kib"],
            "adversarial_max_worker_rss_kib": adversarial["max_worker_peak_rss_kib"],
            "memory_ratio_rss": memory_ratio,
            "required_memory_ratio": REQUIRED_MEMORY_RATIO,
            "memory_passed": memory_passed,
            "cuda_memory_ratio": cuda_memory_ratio,
            "binding_passed": binding_passed,
            "passed": throughput_passed and memory_passed and binding_passed,
        }
        all_gates.append(gate)
        by_worker[str(worker_count)] = {
            "normal": normal,
            "adversarial": adversarial,
            "gate": gate,
        }

    passed = all(gate["passed"] for gate in all_gates)
    worst_throughput_ratio = min(gate["throughput_ratio"] for gate in all_gates)
    worst_memory_ratio = max(gate["memory_ratio_rss"] for gate in all_gates)
    return {
        "schema": "advbind-benchmark-report-v1",
        "workload": workload.to_dict(),
        "worker_counts": list(worker_counts),
        "by_worker": by_worker,
        "gates": all_gates,
        "worst_throughput_ratio": worst_throughput_ratio,
        "worst_memory_ratio_rss": worst_memory_ratio,
        "required_throughput_ratio": REQUIRED_THROUGHPUT_RATIO,
        "required_memory_ratio": REQUIRED_MEMORY_RATIO,
        "passed": passed,
    }
