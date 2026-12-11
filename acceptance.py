#!/usr/bin/env python3
"""End-to-end acceptance checks for the exact-level Brier decomposition.

This script uses only the Python standard library. It compiles the C++20 core,
runs its unit tests, generates deterministic fixtures, computes an independent
high-precision Decimal reference, checks one-shot and sharded CLI results, and
measures the required throughput gate.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
DATA = BUILD / "acceptance-data"
ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"

getcontext().prec = 80


class AcceptanceFailure(RuntimeError):
    pass


CHECKS: list[dict[str, Any]] = []
MAX_ERRORS: dict[str, float] = {}


def record_check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        raise AcceptanceFailure(f"{name}: {detail}")
    return True


def run_command(command: list[str], *, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise AcceptanceFailure(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
        )
    return result


def compile_binary(source: Path, output: Path) -> None:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise AcceptanceFailure("no C++20 compiler found (g++ or clang++)")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        f"-I{ROOT / 'include'}",
        str(source),
        "-o",
        str(output),
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise AcceptanceFailure(
            f"compilation failed: {' '.join(command)}\n{result.stderr}"
        )
    print(f"Compiled {source.relative_to(ROOT)} -> {output.relative_to(ROOT)} with {compiler}")


def decimal_text(value: Decimal) -> str:
    return format(value, "f")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            label = "null" if record["y"] is None else str(record["y"])
            handle.write(
                '{"p": '
                + decimal_text(record["p"])
                + ', "y": '
                + label
                + ', "w": '
                + decimal_text(record["w"])
                + "}\n"
            )


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("probability,label,weight\n")
        for record in records:
            label = "" if record["y"] is None else str(record["y"])
            handle.write(f'{decimal_text(record["p"])},{label},{decimal_text(record["w"])}\n')


def high_precision_reference(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[Decimal, dict[str, Decimal | int]] = {}
    input_count = len(records)
    missing_count = 0
    valid_count = 0
    total_weight = Decimal(0)
    positive_weight = Decimal(0)
    loss_sum = Decimal(0)

    for record in records:
        label = record["y"]
        if label is None:
            missing_count += 1
            continue

        valid_count += 1
        probability = record["p"]
        weight = record["w"]
        group = groups.setdefault(
            probability,
            {"weight": Decimal(0), "positive_weight": Decimal(0), "loss": Decimal(0), "count": 0},
        )
        group["weight"] = group["weight"] + weight
        group["positive_weight"] = group["positive_weight"] + weight * Decimal(label)
        group["loss"] = group["loss"] + weight * (probability - Decimal(label)) ** 2
        group["count"] = int(group["count"]) + 1

        total_weight += weight
        positive_weight += weight * Decimal(label)
        loss_sum += weight * (probability - Decimal(label)) ** 2

    if valid_count == 0 or total_weight == 0:
        return {
            "status": "empty",
            "counts": {
                "input": input_count,
                "missing_label": missing_count,
                "invalid": 0,
                "valid": valid_count,
            },
            "total_weight": total_weight,
            "positive_weight": positive_weight,
            "positive_rate": None,
            "brier_score": None,
            "reliability": None,
            "resolution": None,
            "uncertainty": None,
            "decomposition_score": None,
            "levels": [],
        }

    positive_rate = positive_weight / total_weight
    reliability_numerator = Decimal(0)
    resolution_numerator = Decimal(0)
    level_references: list[dict[str, Any]] = []

    for probability in sorted(groups):
        group = groups[probability]
        weight = group["weight"]
        group_positive = group["positive_weight"]
        observed_rate = group_positive / weight if weight != 0 else None
        reliability_term = Decimal(0)
        resolution_term = Decimal(0)
        if weight > 0:
            reliability_error = probability - observed_rate
            resolution_error = observed_rate - positive_rate
            reliability_term = weight * reliability_error * reliability_error
            resolution_term = weight * resolution_error * resolution_error
            reliability_numerator += reliability_term
            resolution_numerator += resolution_term

        level_references.append(
            {
                "probability": probability,
                "count": int(group["count"]),
                "weight": weight,
                "positive_weight": group_positive,
                "negative_weight": weight - group_positive,
                "observed_positive_rate": observed_rate,
                "reliability_numerator": reliability_term,
                "resolution_numerator": resolution_term,
                "empty": weight == 0,
            }
        )

    reliability = reliability_numerator / total_weight
    resolution = resolution_numerator / total_weight
    uncertainty = positive_rate * (Decimal(1) - positive_rate)
    brier = loss_sum / total_weight
    decomposition = reliability - resolution + uncertainty

    return {
        "status": "ready",
        "counts": {
            "input": input_count,
            "missing_label": missing_count,
            "invalid": 0,
            "valid": valid_count,
        },
        "total_weight": total_weight,
        "positive_weight": positive_weight,
        "positive_rate": positive_rate,
        "brier_score": brier,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "decomposition_score": decomposition,
        "levels": level_references,
    }


def as_float(value: Decimal | None) -> float | None:
    return None if value is None else float(value)


def numeric_close(actual: Any, expected: Decimal | None, tolerance: float = 1e-10) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False
    return abs(float(actual) - float(expected)) <= tolerance


def compare_report(
    name: str,
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    tolerance: float = 1e-10,
) -> float:
    max_error = 0.0

    record_check(f"{name}: status", actual.get("status") == expected["status"],
                 f"actual={actual.get('status')} expected={expected['status']}")

    for count_name in ("input", "missing_label", "invalid", "valid"):
        actual_count = actual.get("counts", {}).get(count_name)
        expected_count = expected["counts"][count_name]
        record_check(
            f"{name}: count {count_name}",
            actual_count == expected_count,
            f"actual={actual_count} expected={expected_count}",
        )

    metric_pairs = [
        ("brier_score", "brier_score"),
        ("reliability", "reliability"),
        ("resolution", "resolution"),
        ("uncertainty", "uncertainty"),
        ("decomposition_score", "decomposition_score"),
        ("positive_rate", "positive_rate"),
        ("total_weight", "total_weight"),
        ("positive_weight", "positive_weight"),
    ]
    for actual_key, expected_key in metric_pairs:
        expected_value = expected[expected_key]
        actual_value = actual.get("metrics", {}).get(actual_key) if actual_key in {
            "brier_score", "reliability", "resolution", "uncertainty", "decomposition_score"
        } else actual.get("weighted", {}).get(actual_key)
        if expected_value is None:
            ok = actual_value is None
            detail = "null"
        else:
            error = abs(float(actual_value) - float(expected_value))
            max_error = max(max_error, error)
            ok = error <= tolerance
            detail = f"error={error:.3e} tolerance={tolerance:g}"
        record_check(f"{name}: {actual_key}", ok, detail)

    actual_levels = actual.get("levels", [])
    expected_levels = expected["levels"]
    record_check(
        f"{name}: level count",
        len(actual_levels) == len(expected_levels),
        f"actual={len(actual_levels)} expected={len(expected_levels)}",
    )

    for index, (actual_level, expected_level) in enumerate(zip(actual_levels, expected_levels)):
        label = f"{name}: level[{index}] p={expected_level['probability']}"
        probability_error = abs(
            float(actual_level["probability"]) - float(expected_level["probability"])
        )
        max_error = max(max_error, probability_error)
        record_check(label + " probability", probability_error <= 1e-12,
                     f"error={probability_error:.3e}")
        record_check(label + " record count",
                     actual_level["record_count"] == expected_level["count"],
                     f"actual={actual_level['record_count']} expected={expected_level['count']}")
        record_check(label + " empty flag",
                     bool(actual_level["empty"]) == expected_level["empty"],
                     f"actual={actual_level['empty']} expected={expected_level['empty']}")

        for field in ("weight", "positive_weight", "negative_weight"):
            error = abs(float(actual_level[field]) - float(expected_level[field]))
            max_error = max(max_error, error)
            record_check(label + f" {field}", error <= tolerance, f"error={error:.3e}")

        for field in ("observed_positive_rate", "reliability_numerator", "resolution_numerator"):
            expected_value = expected_level[field]
            actual_value = actual_level.get(field)
            if expected_value is None:
                ok = actual_value is None
            else:
                error = abs(float(actual_value) - float(expected_value))
                max_error = max(max_error, error)
                ok = error <= tolerance
            record_check(label + f" {field}", ok, f"error={max_error:.3e}")

    MAX_ERRORS[name] = max_error
    print(f"{name}: maximum compared numeric error {max_error:.3e}")
    return max_error


def run_cli_json(cli: Path, *arguments: str) -> dict[str, Any]:
    output_path = DATA / f"cli-{abs(hash(arguments))}.json"
    command = [str(cli), *arguments, "--output", str(output_path)]
    run_command(command, timeout=120)
    return json.loads(output_path.read_text(encoding="utf-8"))


def make_hand_records() -> list[dict[str, Any]]:
    return [
        {"p": Decimal("0.2"), "y": 1, "w": Decimal("1")},
        {"p": Decimal("0.2"), "y": 0, "w": Decimal("2")},
        {"p": Decimal("0.8"), "y": 0, "w": Decimal("1")},
        {"p": Decimal("0.8"), "y": 1, "w": Decimal("1")},
        {"p": Decimal("0.5"), "y": 1, "w": Decimal("1")},
        {"p": Decimal("0.5"), "y": 0, "w": Decimal("1")},
        {"p": Decimal("0.5"), "y": 1, "w": Decimal("2")},
        {"p": Decimal("0.0"), "y": 0, "w": Decimal("1")},
        {"p": Decimal("1.0"), "y": 1, "w": Decimal("1")},
        {"p": Decimal("0.2"), "y": None, "w": Decimal("9")},
        {"p": Decimal("0.9"), "y": None, "w": Decimal("9")},
        {"p": Decimal("0.33"), "y": 0, "w": Decimal("0")},
        {"p": Decimal("0.33"), "y": 1, "w": Decimal("0")},
    ]


def make_random_records() -> list[dict[str, Any]]:
    rng = random.Random(530053)
    probabilities = [Decimal(i) / Decimal(100) for i in range(101)]
    weights = [Decimal("1"), Decimal("1"), Decimal("1"), Decimal("0.5"),
               Decimal("2"), Decimal("0.25"), Decimal("1.5")]
    records: list[dict[str, Any]] = []
    for _ in range(18000):
        probability = rng.choice(probabilities)
        weight = rng.choice(weights)
        if rng.random() < 0.18:
            label = None
        else:
            label = rng.randrange(2)
        records.append({"p": probability, "y": label, "w": weight})
    rng.shuffle(records)
    return records


def make_constant_records(count: int = 10000) -> list[dict[str, Any]]:
    rng = random.Random(5311)
    weights = [Decimal("1"), Decimal("1"), Decimal("2"), Decimal("0.5")]
    records = []
    for i in range(count):
        label = None if i % 37 == 0 else rng.randrange(2)
        records.append({"p": Decimal("0.375"), "y": label, "w": rng.choice(weights)})
    rng.shuffle(records)
    return records


def write_shards(prefix: str, records: list[dict[str, Any]], shard_sizes: list[int] | None = None) -> list[Path]:
    paths: list[Path] = []
    if shard_sizes is None:
        rng = random.Random(f"shard-{prefix}")
        shard_sizes = []
        remaining = len(records)
        while remaining > 0:
            size = min(remaining, rng.randint(1, 137))
            shard_sizes.append(size)
            remaining -= size

    offset = 0
    for index, size in enumerate(shard_sizes):
        path = DATA / f"{prefix}-shard-{index:03d}.jsonl"
        write_jsonl(path, records[offset:offset + size])
        paths.append(path)
        offset += size

    empty_path = DATA / f"{prefix}-shard-empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    paths.append(empty_path)
    return paths


def write_throughput_fixture(path: Path, count: int = 2_000_000, level_count: int = 256) -> None:
    rng = random.Random(530054)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for _ in range(count):
            level_index = rng.randrange(level_count)
            probability_text = f"{level_index / (level_count - 1):.6f}"
            label_text = "null" if rng.random() < 0.15 else str(rng.randrange(2))
            weight_text = "0.5" if rng.randrange(4) == 0 else "1.0"
            handle.write(
                '{"p": ' + probability_text
                + ', "y": ' + label_text
                + ', "w": ' + weight_text + "}\n"
            )


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)

    test_binary = BUILD / "test_brier"
    cli_binary = BUILD / "brier-cli"
    compile_binary(ROOT / "tests" / "test_brier.cpp", test_binary)
    compile_binary(ROOT / "src" / "brier_cli.cpp", cli_binary)

    unit_result = run_command([str(test_binary)], timeout=120)
    record_check("cpp-unit-tests", "All Brier decomposition core tests passed" in unit_result.stdout,
                 unit_result.stdout.strip())

    hand_records = make_hand_records()
    hand_path = DATA / "hand.jsonl"
    write_jsonl(hand_path, hand_records)
    hand_expected = high_precision_reference(hand_records)
    hand_actual = run_cli_json(cli_binary, "analyze", str(hand_path))
    hand_error = compare_report("hand-weighted", hand_actual, hand_expected)
    record_check("accuracy-under-1e-10", hand_error < 1e-10, f"max_error={hand_error:.3e}")

    csv_path = DATA / "sample.csv"
    write_csv(csv_path, hand_records)
    csv_actual = run_cli_json(cli_binary, "analyze", str(csv_path))
    compare_report("csv-input", csv_actual, hand_expected)

    random_records = make_random_records()
    random_path = DATA / "random-shuffled.jsonl"
    write_jsonl(random_path, random_records)
    random_expected = high_precision_reference(random_records)
    random_actual = run_cli_json(cli_binary, "analyze", str(random_path))
    random_error = compare_report("random-one-shot", random_actual, random_expected)
    record_check("random-accuracy-under-1e-10", random_error < 1e-10,
                 f"max_error={random_error:.3e}")

    permuted_records = random_records.copy()
    random.Random(991053).shuffle(permuted_records)
    permuted_path = DATA / "random-repermuted.jsonl"
    write_jsonl(permuted_path, permuted_records)
    permuted_actual = run_cli_json(cli_binary, "analyze", str(permuted_path))
    permuted_error = compare_report("random-reordered", permuted_actual, random_expected)
    record_check("order-invariance-under-1e-10", permuted_error < 1e-10,
                 f"max_error={permuted_error:.3e}")

    shard_paths = write_shards("random", random_records)
    merged_actual = run_cli_json(cli_binary, "merge", *[str(path) for path in shard_paths])
    merged_error = compare_report("random-sharded-merge", merged_actual, random_expected)
    record_check("sharded-accuracy-under-1e-10", merged_error < 1e-10,
                 f"max_error={merged_error:.3e} shards={len(shard_paths)}")
    record_check("shard-count-reported", merged_actual.get("shard_count") == len(shard_paths),
                 f"shard_count={merged_actual.get('shard_count')}")

    constant_records = make_constant_records()
    constant_path = DATA / "all-same.jsonl"
    write_jsonl(constant_path, constant_records)
    constant_expected = high_precision_reference(constant_records)
    constant_actual = run_cli_json(cli_binary, "analyze", str(constant_path))
    constant_error = compare_report("all-same-one-shot", constant_actual, constant_expected)
    constant_shards = write_shards("constant", constant_records, [2500, 2500, 2500, 2500])
    constant_merged = run_cli_json(cli_binary, "merge", *[str(path) for path in constant_shards])
    constant_merged_error = compare_report("all-same-sharded", constant_merged, constant_expected)
    identity_gap = float(constant_actual["metrics"]["identity_gap"])
    resolution_value = float(constant_actual["metrics"]["resolution"])
    record_check("all-same-resolution-zero", abs(resolution_value) < 1e-12,
                 f"resolution={resolution_value:.3e}")
    record_check("all-same-total-identity", identity_gap < 1e-12,
                 f"identity_gap={identity_gap:.3e}")
    record_check("all-same-accuracy-under-1e-10",
                 max(constant_error, constant_merged_error) < 1e-10,
                 f"one_shot={constant_error:.3e} sharded={constant_merged_error:.3e}")

    missing_only = [
        {"p": Decimal("0.1") + Decimal(i) / Decimal(100), "y": None, "w": Decimal(1)}
        for i in range(500)
    ]
    missing_path = DATA / "missing-only.jsonl"
    write_jsonl(missing_path, missing_only)
    missing_actual = run_cli_json(cli_binary, "analyze", str(missing_path))
    record_check("missing-only-empty-status", missing_actual["status"] == "empty",
                 missing_actual.get("empty_reason", ""))
    record_check("missing-only-counts",
                 missing_actual["counts"] == {"input": 500, "missing_label": 500,
                                              "invalid": 0, "valid": 0},
                 json.dumps(missing_actual["counts"], sort_keys=True))
    record_check("missing-only-metrics-null",
                 all(missing_actual["metrics"][key] is None for key in
                     ("brier_score", "reliability", "resolution", "uncertainty")),
                 json.dumps(missing_actual["metrics"], sort_keys=True))

    empty_path = DATA / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    empty_actual = run_cli_json(cli_binary, "analyze", str(empty_path))
    record_check("empty-file-status", empty_actual["status"] == "empty" and
                 empty_actual["counts"]["input"] == 0, json.dumps(empty_actual["counts"]))

    trap_records = [
        {"p": Decimal("0.12"), "y": 1, "w": Decimal(1)} for _ in range(1000)
    ] + [
        {"p": Decimal("0.18"), "y": 0, "w": Decimal(1)} for _ in range(1000)
    ]
    trap_path = DATA / "fixed-bin-mask.jsonl"
    write_jsonl(trap_path, trap_records)
    trap_expected = high_precision_reference(trap_records)
    trap_actual = run_cli_json(cli_binary, "analyze", str(trap_path))
    compare_report("fixed-bin-trap-exact", trap_actual, trap_expected)
    exact_reliability = float(trap_actual["metrics"]["reliability"])
    fixed_bin_reliability = (Decimal("0.15") - Decimal("0.5")) ** 2
    masking_gap = abs(exact_reliability - float(fixed_bin_reliability))
    record_check("fixed-bins-mask-error-demonstrated", masking_gap > 0.1,
                 f"exact_REL={exact_reliability:.12f}, fixed_center_REL={float(fixed_bin_reliability):.12f}, gap={masking_gap:.3f}")

    benchmark_path = DATA / "benchmark.json"
    benchmark_command = [
        str(cli_binary), "benchmark",
        "--records", "2000000",
        "--levels", "100000",
        "--rounds", "5",
        "--missing-ratio", "0.15",
        "--seed", "530053",
        "--output", str(benchmark_path),
    ]
    benchmark_result = subprocess.run(benchmark_command, cwd=ROOT, text=True,
                                      capture_output=True, timeout=300, check=False)
    if benchmark_result.returncode != 0:
        raise AcceptanceFailure(
            f"benchmark failed: {benchmark_result.returncode}\n"
            f"stdout={benchmark_result.stdout[-2000:]}\nstderr={benchmark_result.stderr[-2000:]}"
        )
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    median_rate = float(benchmark["median_records_per_second"])
    record_check("throughput-at-least-2m-per-second", median_rate >= 2_000_000,
                 f"median={median_rate:,.0f} records/s, min={float(benchmark['minimum_records_per_second']):,.0f}")
    record_check("state-grows-with-distinct-levels",
                 int(benchmark["distinct_probability_levels"]) > 90_000,
                 f"levels={benchmark['distinct_probability_levels']}")

    e2e_path = DATA / "throughput-2m.jsonl"
    e2e_report_path = DATA / "throughput-2m-report.json"
    write_throughput_fixture(e2e_path)
    e2e_started = time.perf_counter()
    e2e_result = subprocess.run(
        [str(cli_binary), "analyze", str(e2e_path), "--output", str(e2e_report_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    e2e_seconds = time.perf_counter() - e2e_started
    if e2e_result.returncode != 0:
        raise AcceptanceFailure(
            f"end-to-end throughput CLI failed: {e2e_result.returncode}\n"
            f"stderr={e2e_result.stderr[-2000:]}"
        )
    e2e_report = json.loads(e2e_report_path.read_text(encoding="utf-8"))
    e2e_rate = 2_000_000 / e2e_seconds
    record_check("end-to-end-jsonl-throughput", e2e_rate >= 2_000_000,
                 f"wall={e2e_seconds:.3f}s rate={e2e_rate:,.0f} records/s")
    record_check("end-to-end-jsonl-counts",
                 e2e_report["counts"]["input"] == 2_000_000 and
                 e2e_report["counts"]["missing_label"] > 0 and
                 e2e_report["state"]["distinct_probability_levels"] == 256,
                 json.dumps(e2e_report["counts"], sort_keys=True))

    report = {
        "schema": "brier-decomposition-acceptance/v1",
        "passed": True,
        "check_count": len(CHECKS),
        "checks": CHECKS,
        "max_abs_errors": MAX_ERRORS,
        "benchmark": benchmark,
        "end_to_end_throughput": {
            "records": 2_000_000,
            "elapsed_seconds": e2e_seconds,
            "records_per_second": e2e_rate,
            "input_path": str(e2e_path.relative_to(ROOT)),
        },
        "commands": {
            "unit": str(test_binary.relative_to(ROOT)),
            "cli": str(cli_binary.relative_to(ROOT)),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path = ROOT / "reports" / "acceptance-summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "passed": True,
        "check_count": len(CHECKS),
        "numeric_tolerance": 1e-10,
        "max_abs_errors": MAX_ERRORS,
        "benchmark": {
            "record_count": benchmark["record_count"],
            "levels": benchmark["distinct_probability_levels"],
            "rounds": benchmark["rounds"],
            "missing_ratio": benchmark["missing_ratio"],
            "median_records_per_second": benchmark["median_records_per_second"],
            "minimum_records_per_second": benchmark["minimum_records_per_second"],
            "gate_records_per_second": benchmark["gate_records_per_second"],
            "passed": benchmark["passed"],
        },
        "end_to_end_jsonl": report["end_to_end_throughput"],
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll {len(CHECKS)} acceptance checks passed")
    print(f"Report: {REPORT_PATH}")
    print(f"Summary: {summary_path}")
    print(f"Median throughput: {median_rate:,.0f} records/s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AcceptanceFailure as error:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        failure_report = {
            "schema": "brier-decomposition-acceptance/v1",
            "passed": False,
            "error": str(error),
            "checks": CHECKS,
            "max_abs_errors": MAX_ERRORS,
        }
        REPORT_PATH.write_text(json.dumps(failure_report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(f"\nACCEPTANCE FAILED: {error}", file=sys.stderr)
        print(f"Report: {REPORT_PATH}", file=sys.stderr)
        raise SystemExit(1)
