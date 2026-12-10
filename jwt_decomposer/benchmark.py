"""Throughput and per-token memory probes for the decomposer."""

from __future__ import annotations

import argparse
import base64
import json
import time
import tracemalloc
from collections.abc import Sequence
from typing import Any

from .parser import decompose

REQUIRED_TOKENS_PER_SECOND = 50_000
MEMORY_LIMIT_BYTES = 64 * 1024


def b64url(raw: bytes, *, padded: bool = False) -> str:
    encoded = base64.urlsafe_b64encode(raw)
    return encoded.decode("ascii") if padded else encoded.rstrip(b"=").decode("ascii")


def make_token(index: int = 0) -> str:
    """Build a representative compact token with nested JSON claims."""
    header = {
        "alg": "HS256",
        "typ": "JWT",
        "kid": f"key-{index % 16:02d}",
        "jwk": {"kty": "oct", "use": "sig", "k": b64url(f"secret-{index}".encode())},
    }
    payload = {
        "iss": "jwt-decomposer-benchmark",
        "sub": f"user-{index:06d}",
        "iat": 1_733_900_000 + index,
        "exp": 1_733_903_600 + index,
        "roles": ["reader", "operator", "auditor"],
        "profile": {
            "region": "cn-shanghai",
            "nested": {"enabled": True, "tags": ["a", "b", "c"], "limits": [1, 2, 3]},
        },
    }
    signature = bytes((index + offset) % 256 for offset in range(32))
    return ".".join(
        (
            b64url(json.dumps(header, separators=(",", ":"), sort_keys=True).encode()),
            b64url(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()),
            b64url(signature),
        )
    )


def build_corpus(size: int = 1024) -> list[str]:
    return [make_token(index) for index in range(size)]


def measure_memory(token: str) -> dict[str, int]:
    tracemalloc.start(25)
    try:
        decomposition = decompose(token)
        # Keep the parsed result live until measurement is complete.
        _ = decomposition.payload["sub"]
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"peak_python_allocations_bytes": peak}


def run_benchmark(
    count: int = 50_000,
    *,
    warmup: int = 1_000,
    corpus_size: int = 1024,
) -> dict[str, Any]:
    if count < 1:
        raise ValueError("count must be positive")
    corpus = build_corpus(corpus_size)
    sample = corpus[0]
    memory = measure_memory(sample)

    for index in range(min(warmup, count)):
        result = decompose(corpus[index % corpus_size])
        checksum = len(result.signature) + len(result.header.pairs)

    started = time.perf_counter()
    checksum = 0
    for index in range(count):
        result = decompose(corpus[index % corpus_size])
        checksum += len(result.signature) + len(result.payload.pairs)
        checksum += len(result.header_segment)
    elapsed = time.perf_counter() - started
    rate = count / elapsed if elapsed > 0 else float("inf")
    peak = memory["peak_python_allocations_bytes"]

    report = {
        "count": count,
        "warmup": min(warmup, count),
        "elapsed_seconds": round(elapsed, 6),
        "tokens_per_second": round(rate, 2),
        "required_tokens_per_second": REQUIRED_TOKENS_PER_SECOND,
        "throughput_passed": rate >= REQUIRED_TOKENS_PER_SECOND,
        "sample_token_bytes": len(sample.encode("utf-8")),
        "memory_peak_bytes": peak,
        "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "memory_passed": peak <= MEMORY_LIMIT_BYTES,
        "checksum": checksum,
        "corpus_size": len(corpus),
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the JWT/JWS compact decomposer")
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--warmup", type=int, default=1_000)
    parser.add_argument("--corpus-size", type=int, default=1024)
    parser.add_argument("--output", default="", help="Write JSON report to this path")
    args = parser.parse_args(argv)

    report = run_benchmark(
        args.count,
        warmup=args.warmup,
        corpus_size=args.corpus_size,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")
    return 0 if report["throughput_passed"] and report["memory_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
