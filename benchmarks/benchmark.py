#!/usr/bin/env python3
"""Deterministic throughput, memory, and round-trip benchmark."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import resource
import statistics
import sys
import time
from array import array
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stringdict import StringDictionary, __version__  # noqa: E402
from stringdict._native import build_library  # noqa: E402


MIN_ENCODING_GBPS = 1.0
MAX_MEMORY_RATIO = 0.40
VOCABULARY_SIZE = 200_000
TOKEN_TEXT_BYTES = 13
LINE_BYTES = TOKEN_TEXT_BYTES + 1

PROFILES = {
    "quick": {"requested_mib": 64, "cold_rounds": 2, "warm_rounds": 3, "sample_count": 64},
    "standard": {"requested_mib": 256, "cold_rounds": 2, "warm_rounds": 5, "sample_count": 128},
    "full": {"requested_mib": 1024, "cold_rounds": 3, "warm_rounds": 7, "sample_count": 256},
}


def build_corpus(target_bytes: int) -> tuple[bytes, dict[str, Any]]:
    vocabulary = [f"token_{index:07d}\n".encode("ascii") for index in range(VOCABULARY_SIZE)]
    block = b"".join(vocabulary)
    if len(block) != VOCABULARY_SIZE * LINE_BYTES:
        raise RuntimeError("unexpected vocabulary block size")

    repeats, remainder = divmod(target_bytes, len(block))
    corpus = block * repeats + block[:remainder]
    if len(corpus) != target_bytes:
        raise RuntimeError("corpus length does not match target")

    complete_lines = target_bytes // LINE_BYTES
    partial_bytes = target_bytes % LINE_BYTES
    workload = {
        "targetBytes": target_bytes,
        "targetMib": target_bytes // (1024 * 1024),
        "vocabularySize": VOCABULARY_SIZE,
        "tokenTextBytes": TOKEN_TEXT_BYTES,
        "lineBytes": LINE_BYTES,
        "vocabularyBlockBytes": len(block),
        "fullBlockRepeats": repeats,
        "remainderBytes": remainder,
        "completeLines": complete_lines,
        "partialTailBytes": partial_bytes,
        "construction": "cyclic token_0000000..token_0199999 lines with exact byte truncation",
    }
    return corpus, workload


def sample_positions(token_count: int, sample_count: int) -> list[int]:
    positions = {
        0,
        1,
        VOCABULARY_SIZE - 1,
        VOCABULARY_SIZE,
        VOCABULARY_SIZE + 1,
        token_count - 3,
        token_count - 2,
        token_count - 1,
    }
    rng = random.Random(50047)
    positions.update(rng.randrange(token_count) for _ in range(sample_count))
    return sorted(position for position in positions if 0 <= position < token_count)


def expected_token_at(corpus: bytes, position: int, token_count: int) -> bytes:
    complete_lines = len(corpus) // LINE_BYTES
    has_partial_tail = len(corpus) % LINE_BYTES != 0
    if has_partial_tail and position == token_count - 1:
        return corpus[complete_lines * LINE_BYTES :]
    start = position * LINE_BYTES
    return corpus[start : start + TOKEN_TEXT_BYTES]


def write_json(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_benchmark(profile: str = "full", output_path: str | Path | None = None) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    config = PROFILES[profile]
    target_bytes = int(config["requested_mib"]) * 1024 * 1024
    build_library()

    corpus, workload = build_corpus(target_bytes)

    expected_token_count = workload["completeLines"] + (1 if workload["partialTailBytes"] else 0)
    token_count = expected_token_count
    cold_seconds: list[float] = []
    cold_rates: list[float] = []
    reference_ids: array | None = None
    dictionary: StringDictionary | None = None

    for round_index in range(int(config["cold_rounds"])):
        cold_output = array("I", [0]) * token_count

        started = time.perf_counter()
        fresh_dictionary = StringDictionary(expected_tokens=VOCABULARY_SIZE)
        count, _ = fresh_dictionary.encode_into(
            corpus, cold_output, create=True, compute_checksum=False
        )
        elapsed = time.perf_counter() - started
        if count != token_count:
            raise RuntimeError(f"cold round {round_index} token count mismatch: {count}")

        if reference_ids is None:
            reference_ids = cold_output
            dictionary = fresh_dictionary
        else:
            if cold_output != reference_ids:
                raise RuntimeError(f"cold round {round_index} produced unstable IDs")
            fresh_dictionary.close()

        cold_seconds.append(elapsed)
        cold_rates.append(target_bytes / elapsed / 1e9)

    assert dictionary is not None and reference_ids is not None
    counted = dictionary.count_stream_tokens(corpus)
    if counted != token_count:
        raise RuntimeError(f"token count mismatch: expected={token_count} counted={counted}")
    workload["tokenCount"] = token_count
    workload["countStreamTokens"] = token_count

    output = array("I", [0]) * token_count
    first_count, _ = dictionary.encode_into(corpus, output, create=False)
    if first_count != token_count or output != reference_ids:
        raise RuntimeError("serial reference encoding does not match cold build IDs")

    warm_create_seconds: list[float] = []
    for _ in range(int(config["warm_rounds"])):
        started = time.perf_counter()
        count, _ = dictionary.encode_into(corpus, output, create=True)
        elapsed = time.perf_counter() - started
        if count != token_count or output != reference_ids:
            raise RuntimeError("repeated create encoding changed count or IDs")
        warm_create_seconds.append(elapsed)

    warm_lookup_seconds: list[float] = []
    for _ in range(min(3, int(config["warm_rounds"]))):
        started = time.perf_counter()
        count, _ = dictionary.encode_into(corpus, output, create=False)
        elapsed = time.perf_counter() - started
        if count != token_count or output != reference_ids:
            raise RuntimeError("lookup-only encoding changed count or IDs")
        warm_lookup_seconds.append(elapsed)

    sample_errors: list[str] = []
    sampled = 0
    for position in sample_positions(token_count, int(config["sample_count"])):
        sampled += 1
        identifier = int(output[position])
        actual = dictionary.decode_bytes(identifier)
        expected = expected_token_at(corpus, position, token_count)
        if actual != expected:
            sample_errors.append(
                f"position={position} id={identifier} expected={expected!r} actual={actual!r}"
            )
            if len(sample_errors) >= 5:
                break

    stats = dictionary.memory_stats()
    memory_ratio = stats["allocated_bytes"] / target_bytes
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    median_cold = statistics.median(cold_rates)
    median_warm_create = statistics.median(target_bytes / seconds / 1e9 for seconds in warm_create_seconds)
    median_warm_lookup = statistics.median(target_bytes / seconds / 1e9 for seconds in warm_lookup_seconds)

    boundary_checks = {
        "firstId": int(output[0]),
        "vocabularyLastId": int(output[VOCABULARY_SIZE - 1]),
        "cyclicFirstId": int(output[VOCABULARY_SIZE]),
        "finalTailId": int(output[token_count - 1]),
        "expectedFirstId": 1,
        "expectedVocabularyLastId": VOCABULARY_SIZE,
        "expectedCyclicFirstId": 1,
        "expectedFinalTailId": VOCABULARY_SIZE + 1,
    }
    expected_boundary_keys = {
        "firstId": "expectedFirstId",
        "vocabularyLastId": "expectedVocabularyLastId",
        "cyclicFirstId": "expectedCyclicFirstId",
        "finalTailId": "expectedFinalTailId",
    }
    boundary_ok = all(
        boundary_checks[actual_key] == boundary_checks[expected_key]
        for actual_key, expected_key in expected_boundary_keys.items()
    )
    correctness_passed = (
        not sample_errors
        and boundary_ok
        and stats["record_count"] == VOCABULARY_SIZE + 1
        and token_count == workload["completeLines"] + (1 if workload["partialTailBytes"] else 0)
    )
    memory_passed = memory_ratio <= MAX_MEMORY_RATIO
    throughput_passed = median_cold >= MIN_ENCODING_GBPS
    passed = correctness_passed and memory_passed and throughput_passed

    payload: dict[str, Any] = {
        "generatedAtUnix": int(time.time()),
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "package": "stable-string-dict",
        "packageVersion": __version__,
        "profile": profile,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "implementation": "single-threaded C11 core via ctypes",
        "requirements": {
            "minFirstBuildEncodingGBps": MIN_ENCODING_GBPS,
            "maxDictionaryMemoryRatio": MAX_MEMORY_RATIO,
        },
        "workload": workload,
        "throughput": {
            "gateMetric": "medianColdFirstBuildGBps",
            "coldTimingScope": "fresh StringDictionary construction plus encode_into(create=True); exact output allocation and token-count validation are outside the timed region",
            "coldSeconds": cold_seconds,
            "coldGBps": cold_rates,
            "medianColdGBps": median_cold,
            "minimumColdGBps": min(cold_rates),
            "bestColdGBps": max(cold_rates),
            "warmCreateSeconds": warm_create_seconds,
            "warmCreateGBps": [target_bytes / seconds / 1e9 for seconds in warm_create_seconds],
            "medianWarmCreateGBps": median_warm_create,
            "warmLookupSeconds": warm_lookup_seconds,
            "warmLookupGBps": [target_bytes / seconds / 1e9 for seconds in warm_lookup_seconds],
            "medianWarmLookupGBps": median_warm_lookup,
            "passed": throughput_passed,
        },
        "memory": {
            "dictionaryAllocatedBytes": stats["allocated_bytes"],
            "tableBytes": stats["table_bytes"],
            "recordBytes": stats["record_bytes"],
            "poolCapacityBytes": stats["pool_capacity_bytes"],
            "poolUsedBytes": stats["pool_used_bytes"],
            "tableCapacity": stats["table_capacity"],
            "recordCapacity": stats["record_capacity"],
            "recordCount": stats["record_count"],
            "ratioAllocatedToOriginal": memory_ratio,
            "peakRssKib": peak_rss_kib,
            "passed": memory_passed,
        },
        "correctness": {
            "tokenCount": token_count,
            "repeatedEncodingIdsStable": True,
            "coldRoundsIdsEqual": True,
            "roundtripSamples": sampled,
            "sampleErrors": sample_errors,
            "boundaryChecks": boundary_checks,
            "boundaryOk": boundary_ok,
            "passed": correctness_passed,
        },
        "passed": passed,
    }

    write_json(Path(output_path) if output_path else None, payload)
    dictionary.close()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run stringdict throughput and correctness benchmarks")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "benchmark-report.json")
    args = parser.parse_args(argv)
    report = run_benchmark(args.profile, args.output)
    throughput = report["throughput"]
    memory = report["memory"]
    print(
        f"profile={args.profile} tokens={report['workload']['tokenCount']} "
        f"cold_median={throughput['medianColdGBps']:.3f} GB/s "
        f"warm_create_median={throughput['medianWarmCreateGBps']:.3f} GB/s "
        f"memory_ratio={memory['ratioAllocatedToOriginal']:.4%} "
        f"passed={report['passed']}"
    )
    if report["correctness"]["sampleErrors"]:
        print("sample errors:", report["correctness"]["sampleErrors"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
