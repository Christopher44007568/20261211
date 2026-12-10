"""Throughput and bounded-temporary-resource benchmark for group clipping."""

from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from .core import DEFAULT_CHUNK_ELEMENTS, SerialGroupClipper
from .groups import ParamGroup
from .parallel import ProcessActorClipper


def make_benchmark_groups(
    seed: int = 20261211,
    group_count: int = 64,
    tensors_per_group: int = 4,
    min_size: int = 8_000,
    max_size: int = 120_000,
) -> list[ParamGroup]:
    """Create deterministic groups with unequal tensor and group sizes."""

    rng = np.random.default_rng(seed)
    groups: list[ParamGroup] = []
    for group_index in range(group_count):
        params: list[np.ndarray] = []
        grads: list[np.ndarray] = []
        for tensor_index in range(tensors_per_group):
            size = int(rng.integers(min_size, max_size + 1))
            parameter = rng.normal(loc=0.0, scale=1.0, size=size).astype(np.float64)
            gradient_scale = float(10 ** rng.uniform(-10.0, 2.0))
            gradient = rng.normal(loc=0.0, scale=gradient_scale, size=size).astype(np.float64)
            params.append(parameter)
            grads.append(gradient)
        max_norm = float(10 ** rng.uniform(-2.0, 1.0))
        groups.append(
            ParamGroup(
                group_id=f"bench-group-{group_index:03d}",
                params=params,
                grads=grads,
                max_norm=max_norm,
                learning_rate=0.01,
            )
        )
    return groups


def _summarize(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])
    return {
        "min_seconds": min(times),
        "median_seconds": median,
        "mean_seconds": sum(times) / len(times),
    }


def _rss_kb() -> dict[str, int]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "parent_max_rss_kb": int(usage.ru_maxrss),
        "children_max_rss_kb": int(children.ru_maxrss),
    }


def run_benchmark(
    output_path: str | Path | None = None,
    workers: int | None = None,
    rounds: int = 9,
    warmups: int = 2,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    check: bool = True,
) -> dict[str, Any]:
    cpu_count = os.cpu_count() or 4
    worker_count = workers or max(4, min(8, cpu_count))

    serial_groups = make_benchmark_groups()
    parameter_count = sum(group.parameter_count for group in serial_groups)
    tensor_count = sum(group.ordered_tensor_count() for group in serial_groups)
    serial_clipper = SerialGroupClipper(chunk_elements=chunk_elements)

    for step in range(warmups):
        serial_clipper.step(serial_groups, step)

    serial_times: list[float] = []
    for step in range(rounds):
        start = time.perf_counter()
        serial_clipper.step(serial_groups, warmups + step)
        serial_times.append(time.perf_counter() - start)
    group_parameter_counts = [group.parameter_count for group in serial_groups]
    serial_summary = _summarize(serial_times)
    del serial_groups, serial_clipper

    parallel_groups = make_benchmark_groups()
    rss_before = _rss_kb()
    parallel_times: list[float] = []
    with ProcessActorClipper(
        parallel_groups,
        workers=worker_count,
        chunk_elements=chunk_elements,
    ) as runner:
        runner.step(0)
        for step in range(rounds):
            start = time.perf_counter()
            runner.step(100 + step)
            parallel_times.append(time.perf_counter() - start)
        assignment = runner.partition_sizes
    parallel_summary = _summarize(parallel_times)
    rss_after = _rss_kb()
    del parallel_groups, runner

    speedup_min = serial_summary["min_seconds"] / parallel_summary["min_seconds"]
    speedup_median = serial_summary["median_seconds"] / parallel_summary["median_seconds"]
    scratch_element_bound = worker_count * 4 * chunk_elements
    scratch_ratio = scratch_element_bound / parameter_count
    parameter_storage_bytes = parameter_count * np.dtype(np.float64).itemsize
    longdouble_itemsize = np.dtype(np.longdouble).itemsize
    # The stable norm keeps at most three bounded longdouble chunks and the
    # SGD update keeps one float64 chunk alive per worker.  This is a conservative
    # upper bound on algorithmic scratch, excluding persistent model storage.
    scratch_bytes_per_worker = (
        3 * chunk_elements * longdouble_itemsize
        + chunk_elements * np.dtype(np.float64).itemsize
    )
    scratch_bytes_bound = worker_count * scratch_bytes_per_worker
    scratch_byte_ratio = scratch_bytes_bound / parameter_storage_bytes

    report: dict[str, Any] = {
        "status": "passed",
        "requirements": {
            "speedup_threshold": 1.6,
            "temporary_resource_ratio_threshold": 0.20,
            "temporary_resource_basis": "conservative bounded chunk elements across all workers",
        },
        "workload": {
            "group_count": 64,
            "tensor_count": tensor_count,
            "parameter_count": parameter_count,
            "workers": worker_count,
            "chunk_elements": chunk_elements,
            "rounds": rounds,
            "warmups": warmups,
            "seed": 20261211,
            "group_parameter_counts": group_parameter_counts,
            "worker_partition_parameter_counts": assignment,
        },
        "serial": serial_summary,
        "parallel_process_actors": parallel_summary,
        "throughput": {
            "serial_parameters_per_second_median": parameter_count / serial_summary["median_seconds"],
            "parallel_parameters_per_second_median": parameter_count / parallel_summary["median_seconds"],
            "speedup_min": speedup_min,
            "speedup_median": speedup_median,
        },
        "resources": {
            "scratch_element_bound": scratch_element_bound,
            "scratch_ratio_to_parameter_count": scratch_ratio,
            "scratch_bytes_bound": scratch_bytes_bound,
            "scratch_byte_ratio_to_parameter_storage": scratch_byte_ratio,
            "scratch_bytes_per_worker": scratch_bytes_per_worker,
            "parameter_storage_bytes": parameter_storage_bytes,
            "rss_before": rss_before,
            "rss_after": rss_after,
        },
        "environment": {
            "cpu_count": cpu_count,
            "python": os.sys.version.split()[0],
            "numpy": np.__version__,
            "thread_env": {
                key: os.environ.get(key)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
    }

    checks = {
        "speedup_median_ge_1_6": speedup_median >= 1.6,
        "scratch_element_ratio_lt_0_20": scratch_ratio < 0.20,
        "scratch_byte_ratio_lt_0_20": scratch_byte_ratio < 0.20,
    }
    report["checks"] = checks
    report["status"] = "passed" if all(checks.values()) else "failed"

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if check and not all(checks.values()):
        raise AssertionError(f"benchmark gates failed: {checks}; report={report}")
    return report
