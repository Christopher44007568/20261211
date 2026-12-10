"""Repeated hotspot-query benchmark for the reader."""

from __future__ import annotations

import statistics
import time
from typing import Any, Iterable

from .reader import Reader


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(len(sorted_values) * fraction))
    return sorted_values[index]


def run_benchmark(
    reader: Reader,
    addresses: Iterable[str],
    *,
    iterations: int = 20_000,
    warmup: int = 200,
    target_p99_us: float = 50.0,
    target_working_set_ratio: float = 0.20,
) -> dict[str, Any]:
    """Measure a repeated hot-address workload.

    Every measured query is an exact lookup.  Hot addresses use the exact
    packed-address cache; nearby unlisted addresses still traverse the tree.
    """
    ips = [str(ip) for ip in addresses]
    if not ips:
        raise ValueError("at least one benchmark address is required")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    expected = {}
    for ip in ips:
        expected[ip] = reader.get(ip)
    for _ in range(warmup):
        for ip in ips:
            reader.get(ip)

    durations_ns: list[int] = []
    for index in range(iterations):
        ip = ips[index % len(ips)]
        start = time.perf_counter_ns()
        reader.get(ip)
        durations_ns.append(time.perf_counter_ns() - start)

    for ip in ips:
        if reader.get(ip) != expected[ip]:
            raise AssertionError(f"cached result changed for {ip}")

    durations_us = sorted(value / 1_000.0 for value in durations_ns)
    stats = reader.stats()
    data_size = reader.data_section_size
    auxiliary = reader.auxiliary_bytes
    ratio = auxiliary / data_size if data_size else 0.0
    return {
        "addresses": ips,
        "iterations": iterations,
        "p50_us": statistics.median(durations_us),
        "p95_us": _percentile(durations_us, 0.95),
        "p99_us": _percentile(durations_us, 0.99),
        "max_us": durations_us[-1],
        "mean_us": statistics.fmean(durations_us),
        "data_section_size": data_size,
        "reader_aux_bytes": auxiliary,
        "reader_aux_ratio": ratio,
        "record_cache_bytes": stats["record_cache_bytes"],
        "record_cache_entries": stats["record_cache_entries"],
        "address_cache_entries": stats["address_cache_entries"],
        "target_p99_us": target_p99_us,
        "target_working_set_ratio": target_working_set_ratio,
        "meets_latency": _percentile(durations_us, 0.99) < target_p99_us,
        "meets_working_set": ratio < target_working_set_ratio,
    }


def hotspot_addresses(reader: Reader, limit: int = 4) -> list[str]:
    """Choose a deterministic mix of network starts and ends."""
    addresses: list[str] = []
    for network, _ in reader:
        addresses.append(str(network.network_address))
        if hasattr(network, "broadcast_address"):
            addresses.append(str(network.broadcast_address))
        if len(addresses) >= limit:
            break
    return addresses
