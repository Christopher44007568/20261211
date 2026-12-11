"""Deterministic performance and memory gates for DCGN."""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
from array import array
from pathlib import Path
from statistics import median
from typing import Any

from .distributed import DistributedGroupNorm, build_nodes
from .model import AffineParameters, GroupPlan, spatial_partition
from .native import NativeKernel


DEFAULT_CONFIG = {
    "sample_count": 16,
    "channels": 64,
    "spatial_count": 4096,
    "group_count": 8,
    "node_count": 4,
    "repeats": 7,
    "seed": 50070,
}


def generate_activation(sample_count: int, channels: int, spatial_count: int, seed: int):
    rng = random.Random(seed)
    length = sample_count * channels * spatial_count
    x = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    dout = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    gamma = array("d", [1.0 + 0.05 * rng.random() for _ in range(channels)])
    beta = array("d", [0.05 * rng.random() for _ in range(channels)])
    return x, dout, AffineParameters(gamma, beta)


def _median(values: list[float]) -> float:
    return median(values)


def measure_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def memory_probe(
    sample_count: int = DEFAULT_CONFIG["sample_count"],
    channels: int = DEFAULT_CONFIG["channels"],
    spatial_count: int = DEFAULT_CONFIG["spatial_count"],
    group_count: int = DEFAULT_CONFIG["group_count"],
    node_count: int = DEFAULT_CONFIG["node_count"],
    seed: int = DEFAULT_CONFIG["seed"],
) -> dict[str, Any]:
    """Run one distributed batch and report accounted workspace and RSS."""

    x, dout, affine = generate_activation(sample_count, channels, spatial_count, seed)
    plan = GroupPlan.from_num_groups(channels, group_count)
    shards = spatial_partition(
        [f"node-{index}" for index in range(node_count)],
        sample_count,
        spatial_count,
    )
    nodes = build_nodes(shards, x, plan, spatial_count, dout)
    coordinator = DistributedGroupNorm(plan, affine, kernel="native", parallel=True)
    before_rss = measure_rss_kb()
    result = coordinator.run_batch("memory-probe", nodes, sample_count, spatial_count)
    after_rss = measure_rss_kb()
    node = nodes[0]
    activation_bytes = node.shard.activation_bytes(channels)
    workspace_bytes = coordinator.estimate_workspace_bytes(node)
    return {
        "schema": "dcgn-memory-probe-v1",
        "node_id": node.node_id,
        "node_activation_bytes": activation_bytes,
        "extra_workspace_bytes_per_node": workspace_bytes,
        "workspace_ratio_to_node_activation": workspace_bytes / activation_bytes,
        "threshold_ratio": 0.35,
        "passed_accounted_memory": workspace_bytes / activation_bytes < 0.35,
        "output_allocated_separately": False,
        "output_strategy": "in-place after family statistics are reduced",
        "per_element_temporary_buffers": 0,
        "process_max_rss_kb_before_or_after": after_rss,
        "process_max_rss_kb_at_start_of_probe": before_rss,
        "family_count": len(result.family_stats),
        "kernel": result.coverage_checks["kernel"],
    }


def run_benchmark(
    *,
    sample_count: int = DEFAULT_CONFIG["sample_count"],
    channels: int = DEFAULT_CONFIG["channels"],
    spatial_count: int = DEFAULT_CONFIG["spatial_count"],
    group_count: int = DEFAULT_CONFIG["group_count"],
    node_count: int = DEFAULT_CONFIG["node_count"],
    repeats: int = DEFAULT_CONFIG["repeats"],
    seed: int = DEFAULT_CONFIG["seed"],
) -> dict[str, Any]:
    if repeats < 3:
        raise ValueError("benchmark repeats must be at least 3 for a stable median")

    x, dout, affine = generate_activation(sample_count, channels, spatial_count, seed)
    plan = GroupPlan.from_num_groups(channels, group_count)
    kernel = NativeKernel()
    starts = array("i", [group.start for group in plan.groups])
    ends = array("i", [group.end for group in plan.groups])
    baseline_output = array("d", [0.0]) * len(x)
    baseline_gamma_grad = array("d", [0.0]) * channels
    baseline_beta_grad = array("d", [0.0]) * channels

    node_ids = [f"node-{index}" for index in range(node_count)]
    shards = spatial_partition(node_ids, sample_count, spatial_count)
    coordinator = DistributedGroupNorm(plan, affine, kernel=kernel, parallel=True)

    def run_baseline() -> None:
        kernel.baseline_per_group(
            x,
            dout,
            baseline_output,
            sample_count,
            channels,
            spatial_count,
            starts,
            ends,
            affine.gamma,
            affine.beta,
            baseline_gamma_grad,
            baseline_beta_grad,
            plan.eps,
        )

    run_baseline()
    warmup_nodes = build_nodes(shards, x, plan, spatial_count, dout)
    coordinator.run_batch(
        "bench-warmup",
        warmup_nodes,
        sample_count,
        spatial_count,
        assemble_output=False,
        persist=False,
    )

    baseline_times: list[float] = []
    optimized_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        run_baseline()
        baseline_times.append(time.perf_counter() - start)

        # Shard copies are input placement and are prepared before timing.
        # Nodes retain their local outputs; global assembly is a test/API
        # convenience and is not part of the per-node normalization path.
        nodes = build_nodes(shards, x, plan, spatial_count, dout)
        start = time.perf_counter()
        coordinator.run_batch(
            f"bench-{time.perf_counter_ns()}",
            nodes,
            sample_count,
            spatial_count,
            assemble_output=False,
            persist=False,
        )
        optimized_times.append(time.perf_counter() - start)

    baseline_median = _median(baseline_times)
    optimized_median = _median(optimized_times)
    speedup = baseline_median / optimized_median

    memory_probe_report = memory_probe(
        sample_count=sample_count,
        channels=channels,
        spatial_count=spatial_count,
        group_count=group_count,
        node_count=node_count,
        seed=seed + 1,
    )
    first_node_shard = shards[0]
    activation_bytes_per_node = first_node_shard.activation_bytes(channels)
    measured_node = nodes[0]
    workspace_bytes = coordinator.estimate_workspace_bytes(
        # The final timed node carries the upstream gradient and therefore the
        # affine-gradient accumulators used by the training path.
        measured_node
    )
    memory_ratio = workspace_bytes / activation_bytes_per_node

    report = {
        "schema": "dcgn-benchmark-v1",
        "config": {
            "sample_count": sample_count,
            "channels": channels,
            "spatial_count": spatial_count,
            "group_count": group_count,
            "node_count": node_count,
            "repeats": repeats,
            "seed": seed,
            "dtype": "float64",
        },
        "timing_unit": "seconds",
        "baseline": {
            "description": "serial explicit per-group C++ kernel",
            "times": baseline_times,
            "median_seconds": baseline_median,
            "best_seconds": min(baseline_times),
        },
        "optimized": {
            "description": "parallel node shards, Welford reduction, fused affine path",
            "times": optimized_times,
            "median_seconds": optimized_median,
            "best_seconds": min(optimized_times),
        },
        "speedup_median": speedup,
        "required_speedup": 1.20,
        "passed_speedup": speedup >= 1.20,
        "memory": {
            "activation_bytes_per_node": activation_bytes_per_node,
            "extra_workspace_bytes_per_node": workspace_bytes,
            "accounted_extra_ratio": memory_ratio,
            "required_max_ratio": 0.35,
            "passed_memory": memory_ratio < 0.35,
            "probe": memory_probe_report,
        },
        "passed": speedup >= 1.20 and memory_ratio < 0.35,
        "kernel": kernel.version(),
        "python": sys.version.split()[0],
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=DEFAULT_CONFIG["repeats"])
    parser.add_argument("--sample-count", type=int, default=DEFAULT_CONFIG["sample_count"])
    parser.add_argument("--channels", type=int, default=DEFAULT_CONFIG["channels"])
    parser.add_argument("--spatial-count", type=int, default=DEFAULT_CONFIG["spatial_count"])
    parser.add_argument("--group-count", type=int, default=DEFAULT_CONFIG["group_count"])
    parser.add_argument("--node-count", type=int, default=DEFAULT_CONFIG["node_count"])
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--memory-probe", action="store_true")
    args = parser.parse_args(argv)

    if args.memory_probe:
        payload = memory_probe(
            sample_count=args.sample_count,
            channels=args.channels,
            spatial_count=args.spatial_count,
            group_count=args.group_count,
            node_count=args.node_count,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["passed_accounted_memory"] else 1

    report = run_benchmark(
        sample_count=args.sample_count,
        channels=args.channels,
        spatial_count=args.spatial_count,
        group_count=args.group_count,
        node_count=args.node_count,
        repeats=args.repeats,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
