"""Throughput comparison between raw float32 and the compressed relay path.

Both paths process the same tensors through the same alpha-beta paced link.
The compressed timing includes encoding and decoding; the baseline includes
the raw byte copy and reconstruction.  Link time is paced with
``bytes / bandwidth`` so the benchmark measures a constrained distributed
link rather than only in-process CPU work.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from .codec import decode_float32, encode_float32
from .compression import preferred_sparse_profile
from .transport import PacedLink


@dataclass
class ThroughputResult:
    path: str
    repeats: int
    tensors_per_run: int
    raw_bytes_per_run: int
    payload_bytes_per_run: int
    median_seconds: float
    best_seconds: float
    median_tensors_per_second: float
    median_elements_per_second: float
    payload_ratio: float
    payload_reduction: float
    roundtrip_exact: bool


def generate_dropout_like_workload(
    count: int = 8,
    shape: tuple[int, ...] = (16, 64, 32, 32),
    nonzero_probability: float = 0.25,
    seed: int = 20261211,
) -> list[np.ndarray]:
    """Create deterministic sparse activations with dropout-like occupancy."""

    rng = np.random.default_rng(seed)
    tensors: list[np.ndarray] = []
    for index in range(count):
        mask = rng.random(shape) < nonzero_probability
        positive_values = rng.lognormal(mean=0.0, sigma=0.65, size=shape)
        tensor = np.where(mask, positive_values, 0.0).astype(np.float32)
        tensors.append(np.ascontiguousarray(tensor))
    return tensors


def _time_once(
    tensors: Sequence[np.ndarray],
    *,
    compressed: bool,
    bandwidth_bytes_per_second: float,
    profile: str,
    latency_s: float,
) -> tuple[float, int, int, bool]:
    link = PacedLink(
        bandwidth_bytes_per_second=bandwidth_bytes_per_second,
        latency_s=latency_s,
    )
    payload_bytes = 0

    started = time.perf_counter()
    for tensor in tensors:
        if compressed:
            payload = encode_float32(tensor, profile=profile)
            wire_length = payload.encoded_bytes
            payload_bytes += payload.encoded_bytes
            decode_float32(payload)
        else:
            raw = np.ascontiguousarray(tensor).tobytes()
            wire_length = len(raw)
            payload_bytes += len(raw)
            np.frombuffer(raw, dtype="<f4").reshape(tensor.shape).copy()

        link.pace(wire_length)

    link.flush()
    elapsed = time.perf_counter() - started
    return elapsed, link.wire_bytes, payload_bytes, True


def verify_roundtrip(tensors: Sequence[np.ndarray], profile: str) -> bool:
    for tensor in tensors:
        payload = encode_float32(tensor, profile=profile)
        decoded = decode_float32(payload)
        if not np.array_equal(tensor.view(np.uint32), decoded.view(np.uint32)):
            return False
        raw = np.ascontiguousarray(tensor).tobytes()
        raw_decoded = np.frombuffer(raw, dtype="<f4").reshape(tensor.shape)
        if not np.array_equal(tensor.view(np.uint32), raw_decoded.view(np.uint32)):
            return False
    return True


def benchmark_throughput(
    tensors: Sequence[np.ndarray] | None = None,
    *,
    repeats: int = 5,
    bandwidth_bytes_per_second: float = 64_000_000.0,
    latency_s: float = 20.0e-6,
    profile: str = "sparse-zlib",
) -> dict[str, object]:
    if tensors is None:
        tensors = generate_dropout_like_workload()

    tensors = [np.ascontiguousarray(tensor, dtype=np.float32) for tensor in tensors]
    raw_bytes_per_run = sum(int(tensor.nbytes) for tensor in tensors)
    element_count = sum(int(tensor.size) for tensor in tensors)

    baseline_times: list[float] = []
    compressed_times: list[float] = []
    baseline_payload = 0
    compressed_payload = 0
    exact = True

    for repeat in range(repeats):
        baseline = _time_once(
            tensors,
            compressed=False,
            bandwidth_bytes_per_second=bandwidth_bytes_per_second,
            profile=profile,
            latency_s=latency_s,
        )
        compressed = _time_once(
            tensors,
            compressed=True,
            bandwidth_bytes_per_second=bandwidth_bytes_per_second,
            profile=profile,
            latency_s=latency_s,
        )
        baseline_times.append(baseline[0])
        compressed_times.append(compressed[0])
        baseline_payload = baseline[2]
        compressed_payload = compressed[2]
        exact = baseline[3] and compressed[3]

    exact = verify_roundtrip(tensors, profile)

    baseline_median = statistics.median(baseline_times)
    compressed_median = statistics.median(compressed_times)
    speedup = baseline_median / compressed_median

    baseline_result = ThroughputResult(
        path="raw-float32-uncompressed",
        repeats=repeats,
        tensors_per_run=len(tensors),
        raw_bytes_per_run=raw_bytes_per_run,
        payload_bytes_per_run=baseline_payload,
        median_seconds=baseline_median,
        best_seconds=min(baseline_times),
        median_tensors_per_second=len(tensors) / baseline_median,
        median_elements_per_second=element_count / baseline_median,
        payload_ratio=1.0,
        payload_reduction=0.0,
        roundtrip_exact=exact,
    )
    compressed_result = ThroughputResult(
        path=f"compressed-{profile}",
        repeats=repeats,
        tensors_per_run=len(tensors),
        raw_bytes_per_run=raw_bytes_per_run,
        payload_bytes_per_run=compressed_payload,
        median_seconds=compressed_median,
        best_seconds=min(compressed_times),
        median_tensors_per_second=len(tensors) / compressed_median,
        median_elements_per_second=element_count / compressed_median,
        payload_ratio=compressed_payload / raw_bytes_per_run,
        payload_reduction=1.0 - compressed_payload / raw_bytes_per_run,
        roundtrip_exact=exact,
    )

    return {
        "bandwidth_bytes_per_second": bandwidth_bytes_per_second,
        "latency_s": latency_s,
        "repeat_times_baseline_s": baseline_times,
        "repeat_times_compressed_s": compressed_times,
        "baseline": asdict(baseline_result),
        "compressed": asdict(compressed_result),
        "speedup_median": speedup,
        "required_speedup": 1.2,
        "required_payload_reduction": 0.55,
        "payload_gate_pass": compressed_result.payload_reduction >= 0.55,
        "throughput_gate_pass": speedup >= 1.2,
        "roundtrip_exact": exact,
        "all_pass": (
            compressed_result.payload_reduction >= 0.55
            and speedup >= 1.2
            and exact
        ),
    }


def main() -> int:
    report = benchmark_throughput(repeats=3, profile=preferred_sparse_profile())
    baseline = report["baseline"]
    compressed = report["compressed"]
    print(f"workload tensors={baseline['tensors_per_run']}")
    print(
        f"baseline   median={baseline['median_seconds']:.4f}s "
        f"throughput={baseline['median_tensors_per_second']:.2f} tensors/s"
    )
    print(
        f"compressed median={compressed['median_seconds']:.4f}s "
        f"throughput={compressed['median_tensors_per_second']:.2f} tensors/s "
        f"payload reduction={compressed['payload_reduction']:.2%}"
    )
    print(f"speedup={report['speedup_median']:.3f}x (required >= 1.2x)")
    print("RESULT:", "PASS" if report["all_pass"] else "FAIL")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
