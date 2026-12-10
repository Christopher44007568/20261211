#!/usr/bin/env python3
"""End-to-end acceptance checks for the tail dependence estimator.

This script uses only the Python standard library. It builds the Rust CLI,
cross-checks its JSON reports against an independent whole-batch rank
reference, exercises persistent shards and edge cases, and runs the 1,000,000
records/s performance gate.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
GATE_RPS = 1_000_000.0


def find_cargo() -> str:
    env_cargo = os.environ.get("CARGO")
    if env_cargo and Path(env_cargo).exists():
        return env_cargo
    toolchain_cargo = Path(
        "/home/hj/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin/cargo"
    )
    if toolchain_cargo.exists():
        return str(toolchain_cargo)
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    raise RuntimeError("cargo was not found")


def run_command(
    command: list[str],
    *,
    cwd: Path | None = None,
    log_path: Path | None = None,
    timeout: int = 300,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.run(
        command,
        cwd=str(cwd or ROOT),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
        env=env,
    )
    if log_path is not None:
        log_path.write_text(
            f"$ {' '.join(command)}\n\nSTDOUT:\n{process.stdout}\n\nSTDERR:\n{process.stderr}\n",
            encoding="utf-8",
        )
    return process


# ---------------------------------------------------------------------------
# Independent high-precision batch reference
# ---------------------------------------------------------------------------


def betacf(a: float, b: float, x: float) -> float:
    max_iterations = 250
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iterations + 1):
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    prefix = math.exp(-log_beta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        result = prefix * betacf(a, b, x) / a
    else:
        result = 1.0 - prefix * betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, result))


def beta_quantile(p: float, a: float, b: float) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(110):
        mid = (low + high) * 0.5
        if regularized_beta(a, b, mid) < p:
            low = mid
        else:
            high = mid
    return (low + high) * 0.5


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else beta_quantile(alpha / 2.0, k, n - k + 1)
    high = 1.0 if k == n else beta_quantile(1.0 - alpha / 2.0, k + 1, n - k)
    return min(low, high), max(low, high)


def numeric_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return None if math.isnan(number) else number
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"null", "na", "n/a", "nan"}:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        return None if math.isnan(number) else number
    return None


def classify_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid: list[tuple[float, float]] = []
    missing_x = missing_y = invalid_x = invalid_y = 0
    for record in records:
        raw_x = record.get("x")
        raw_y = record.get("y")
        x = numeric_value(raw_x)
        y = numeric_value(raw_y)
        if raw_x is None:
            missing_x += 1
        elif x is None:
            invalid_x += 1
        if raw_y is None:
            missing_y += 1
        elif y is None:
            invalid_y += 1
        if x is not None and y is not None:
            valid.append((x, y))
    return {
        "valid": valid,
        "records_seen": len(records),
        "missing_x": missing_x,
        "missing_y": missing_y,
        "invalid_x": invalid_x,
        "invalid_y": invalid_y,
    }


def tail_membership(values: list[float], target: int, upper: bool) -> dict[str, Any] | None:
    n = len(values)
    if n == 0:
        return None
    ordered = sorted(values)
    k = min(target, n)
    if upper:
        cutoff = ordered[n - k]
        selected = {value for value in values if value >= cutoff}
        group_counts = Counter(value for value in values if value in selected)
        groups = sorted(group_counts.items(), key=lambda item: item[0], reverse=True)
        more_extreme = sum(count for _, count in groups[:-1])
        tie_count = groups[-1][1]
        average_rank = n - more_extreme - (tie_count - 1) / 2.0
        extreme = groups[0][0]
    else:
        cutoff = ordered[k - 1]
        selected = {value for value in values if value <= cutoff}
        group_counts = Counter(value for value in values if value in selected)
        groups = sorted(group_counts.items(), key=lambda item: item[0])
        more_extreme = sum(count for _, count in groups[:-1])
        tie_count = groups[-1][1]
        average_rank = more_extreme + (tie_count + 1) / 2.0
        extreme = groups[0][0]
    return {
        "cutoff": cutoff,
        "extreme": extreme,
        "count": sum(group_counts.values()),
        "average_rank_cutoff": average_rank,
        "selected": selected,
    }


def select_direction(quadrants: list[dict[str, Any]], focus: str = "auto") -> tuple[str, str]:
    if focus == "upper":
        return "upper", "uu"
    if focus == "lower":
        return "lower", "ll"
    if focus == "cross":
        chosen = max(
            (q for q in quadrants if q["key"] in {"ul", "lu"}),
            key=lambda q: q["dependence_ratio"] or 0.0,
        )
        return "cross", chosen["key"]
    if all(q["joint_count"] == 0 for q in quadrants):
        return "none", "none"
    chosen = max(quadrants, key=lambda q: q["dependence_ratio"] or 0.0)
    direction = {"uu": "upper", "ll": "lower"}.get(chosen["key"], "cross")
    return direction, chosen["key"]


def reference_report(
    records: list[dict[str, Any]],
    budget_kind: str,
    budget_value: float,
    confidence: float = 0.95,
    focus: str = "auto",
) -> dict[str, Any]:
    classified = classify_records(records)
    pairs = classified["valid"]
    n = len(pairs)
    if budget_kind == "count":
        target = int(budget_value)
    else:
        target = max(1, math.ceil(budget_value * n)) if n else 0

    if n == 0:
        quadrants = [
            {
                "key": key,
                "joint_count": 0,
                "joint_tail_probability": None,
                "marginal_x_tail_count": 0,
                "marginal_y_tail_count": 0,
                "conditional_y_given_x": None,
                "conditional_x_given_y": None,
                "independence_expected_count": None,
                "dependence_ratio": None,
                "interval_low": None,
                "interval_high": None,
                "x_endpoint": None,
                "y_endpoint": None,
            }
            for key in ("uu", "ll", "ul", "lu")
        ]
        direction, primary = select_direction(quadrants, focus)
        return {
            "status": "empty",
            "n": 0,
            "sample": classified,
            "direction": direction,
            "primary_quadrant": primary,
            "quadrants": {q["key"]: q for q in quadrants},
        }

    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    xu = tail_membership(xs, target, True)
    xl = tail_membership(xs, target, False)
    yu = tail_membership(ys, target, True)
    yl = tail_membership(ys, target, False)

    counts = {"uu": 0, "ll": 0, "ul": 0, "lu": 0}
    for x, y in pairs:
        x_rank = x
        y_rank = y
        if x_rank in xu["selected"] and y_rank in yu["selected"]:
            counts["uu"] += 1
        if x_rank in xl["selected"] and y_rank in yl["selected"]:
            counts["ll"] += 1
        if x_rank in xu["selected"] and y_rank in yl["selected"]:
            counts["ul"] += 1
        if x_rank in xl["selected"] and y_rank in yu["selected"]:
            counts["lu"] += 1

    endpoint_map = {"xu": xu, "xl": xl, "yu": yu, "yl": yl}
    specs = [
        ("uu", "upper_upper", "xu", "yu"),
        ("ll", "lower_lower", "xl", "yl"),
        ("ul", "upper_lower", "xu", "yl"),
        ("lu", "lower_upper", "xl", "yu"),
    ]
    quadrants: list[dict[str, Any]] = []
    for key, orientation, x_key, y_key in specs:
        xm = endpoint_map[x_key]
        ym = endpoint_map[y_key]
        j = counts[key]
        mx = xm["count"]
        my = ym["count"]
        probability = j / n
        cyx = j / mx if mx else None
        cxy = j / my if my else None
        expected = mx * my / n
        ratio = probability / expected if expected > 0 else None
        low, high = clopper_pearson(j, n, confidence)
        if j == 0:
            association = "absent"
        elif j * n > mx * my:
            association = "positive_excess"
        elif j * n < mx * my:
            association = "negative_deficit"
        else:
            association = "independent"
        quadrants.append(
            {
                "key": key,
                "orientation": orientation,
                "joint_count": j,
                "joint_tail_probability": probability,
                "marginal_x_tail_count": mx,
                "marginal_y_tail_count": my,
                "conditional_y_given_x": cyx,
                "conditional_x_given_y": cxy,
                "independence_expected_count": expected,
                "dependence_ratio": ratio,
                "association": association,
                "interval_low": low,
                "interval_high": high,
                "x_endpoint": xm,
                "y_endpoint": ym,
            }
        )

    direction, primary = select_direction(quadrants, focus)
    return {
        "status": "ok",
        "n": n,
        "sample": classified,
        "direction": direction,
        "primary_quadrant": primary,
        "quadrants": {q["key"]: q for q in quadrants},
    }


# ---------------------------------------------------------------------------
# Scenario data
# ---------------------------------------------------------------------------


def build_scenarios() -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(50076)
    strong: list[dict[str, Any]] = []
    for i in range(500):
        if i < 80:
            x = float(rng.randrange(0, 12))
            y = float((int(x) * 3 + rng.randrange(0, 5)) % 12)
        elif i < 420:
            x = round(rng.uniform(0.0, 100.0), 3)
            y = round(x + rng.gauss(0.0, 4.0), 3)
        else:
            level = i - 420
            x = float(200 + (level % 10))
            y = float(200 + (level % 10) + (1 if level % 17 == 0 else 0))
        strong.append({"x": x, "y": y})

    strong.extend(
        [
            {"x": None, "y": 1.0},
            {"x": 1.0, "y": None},
            {"x": None, "y": None},
            {"x": float("nan"), "y": 2.0},
        ]
    )

    tiny = [{"x": float(i), "y": float(i * 7 + (i % 3))} for i in range(1, 12)]
    tiny.extend([{"x": 12.0, "y": 84.0}, {"x": 12.0, "y": 84.0}])

    independent = [
        {"x": rng.random(), "y": rng.random()}
        for _ in range(1000)
    ]
    for i, record in enumerate(independent):
        if i % 37 == 0:
            record["x"] = float(rng.randrange(0, 20))
        if i % 41 == 0:
            record["y"] = float(rng.randrange(0, 20))

    scale_source = [dict(record) for record in strong[:300] if record["x"] is not None and record["y"] is not None and not math.isnan(float(record["x"]))]
    scaled = [
        {"x": record["x"] * 987_654.321 + 12_345.678, "y": record["y"] * 0.000_123 - 7.0}
        for record in scale_source
    ]

    return {
        "strong_duplicate_ties": strong,
        "tiny_extreme_tail": tiny,
        "empty_sample": [],
        "independent_probability": independent,
        "scale_change": scaled,
        "scale_source": scale_source,
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=True))
            handle.write("\n")


def chunk_records(records: list[dict[str, Any]], sizes: list[int]) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    start = 0
    size_index = 0
    while start < len(records):
        size = sizes[size_index % len(sizes)]
        chunks.append(records[start : start + size])
        start += size
        size_index += 1
    return chunks


# ---------------------------------------------------------------------------
# Comparison and reporting
# ---------------------------------------------------------------------------


class CheckRecorder:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        self.checks.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            self.failures.append(f"{name}: {detail}")

    def compare_number(
        self,
        name: str,
        actual: float | None,
        expected: float | None,
        tolerance: float = 1e-10,
        relative: float = 1e-12,
    ) -> None:
        if actual is None or expected is None:
            self.check(name, actual == expected, f"actual={actual!r} expected={expected!r}")
            return
        scale = max(abs(expected), 1.0)
        delta = abs(actual - expected)
        self.check(
            name,
            math.isfinite(actual) and delta <= max(tolerance, relative * scale),
            f"actual={actual!r} expected={expected!r} delta={delta:.3g}",
        )


def cli_json(binary: Path, arguments: list[str], timeout: int = 180) -> dict[str, Any]:
    process = run_command([str(binary), *arguments], timeout=timeout)
    if process.returncode != 0:
        raise AssertionError(
            f"CLI failed ({process.returncode}): {' '.join(arguments)}\n"
            f"STDOUT:\n{process.stdout[-4000:]}\nSTDERR:\n{process.stderr[-4000:]}"
        )
    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError as error:
        raise AssertionError(f"CLI did not return JSON: {error}\n{process.stdout[:4000]}") from error


def compare_to_reference(
    recorder: CheckRecorder,
    scenario: str,
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    recorder.check(f"{scenario}/status", actual.get("status") == expected["status"], str(actual.get("status")))
    recorder.check(f"{scenario}/n", actual.get("n") == expected["n"], f"{actual.get('n')} != {expected['n']}")

    actual_sample = actual.get("sample", {})
    expected_sample = expected["sample"]
    for field in ("records_seen", "missing_x", "missing_y", "invalid_x", "invalid_y"):
        recorder.check(
            f"{scenario}/{field}",
            actual_sample.get(field) == expected_sample[field],
            f"{actual_sample.get(field)} != {expected_sample[field]}",
        )

    recorder.check(
        f"{scenario}/direction",
        actual.get("direction") == expected["direction"],
        f"{actual.get('direction')} != {expected['direction']}",
    )
    recorder.check(
        f"{scenario}/primary_quadrant",
        actual.get("primary_quadrant") == expected["primary_quadrant"],
        f"{actual.get('primary_quadrant')} != {expected['primary_quadrant']}",
    )

    actual_quadrants = {q["key"]: q for q in actual.get("quadrants", [])}
    for key in ("uu", "ll", "ul", "lu"):
        prefix = f"{scenario}/{key}"
        a = actual_quadrants.get(key, {})
        e = expected["quadrants"][key]
        for field in ("joint_count", "marginal_x_tail_count", "marginal_y_tail_count", "association"):
            if field == "association" and expected["status"] == "empty":
                continue
            recorder.check(f"{prefix}/{field}", a.get(field) == e[field], f"{a.get(field)!r} != {e[field]!r}")

        for field in (
            "joint_tail_probability",
            "conditional_y_given_x",
            "conditional_x_given_y",
            "independence_expected_count",
            "dependence_ratio",
        ):
            recorder.compare_number(f"{prefix}/{field}", a.get(field), e[field], tolerance=1e-12)

        interval = a.get("probability_interval")
        if e["interval_low"] is None:
            recorder.check(f"{prefix}/interval-null", interval is None, repr(interval))
        else:
            recorder.check(f"{prefix}/interval-method", interval is not None and interval.get("method") == "clopper_pearson", repr(interval))
            if interval:
                recorder.compare_number(f"{prefix}/ci-lower", interval.get("lower"), e["interval_low"], tolerance=2e-9)
                recorder.compare_number(f"{prefix}/ci-upper", interval.get("upper"), e["interval_high"], tolerance=2e-9)
                recorder.check(f"{prefix}/ci-ordered", interval["lower"] <= interval["upper"], repr(interval))

        for side, endpoint_key in (("x", "x_endpoint"), ("y", "y_endpoint")):
            ae = a.get(f"{side}_tail_endpoint", {})
            ee = e[endpoint_key]
            if ee is None:
                recorder.check(f"{prefix}/{side}-endpoint-empty", ae.get("cutoff_value") is None, repr(ae))
            else:
                recorder.compare_number(
                    f"{prefix}/{side}/cutoff",
                    ae.get("cutoff_value"),
                    ee["cutoff"],
                    tolerance=1e-10,
                    relative=1e-14,
                )
                recorder.compare_number(
                    f"{prefix}/{side}/extreme",
                    ae.get("observed_extreme_value"),
                    ee["extreme"],
                    tolerance=1e-10,
                    relative=1e-14,
                )
                recorder.compare_number(
                    f"{prefix}/{side}/average-rank",
                    ae.get("average_rank_cutoff"),
                    ee["average_rank_cutoff"],
                    tolerance=1e-10,
                )
                recorder.check(
                    f"{prefix}/{side}/tail-count",
                    ae.get("tail_count") == ee["count"],
                    f"{ae.get('tail_count')} != {ee['count']}",
                )


def compare_rank_invariance(recorder: CheckRecorder, name: str, original: dict[str, Any], transformed: dict[str, Any]) -> None:
    recorder.check(f"{name}/n", original["n"] == transformed["n"], f"{original['n']} != {transformed['n']}")
    recorder.check(
        f"{name}/direction",
        original["direction"] == transformed["direction"],
        f"{original['direction']} != {transformed['direction']}",
    )
    original_q = {q["key"]: q for q in original["quadrants"]}
    transformed_q = {q["key"]: q for q in transformed["quadrants"]}
    for key in original_q:
        a = original_q[key]
        b = transformed_q[key]
        recorder.check(
            f"{name}/{key}/counts",
            (a["joint_count"], a["marginal_x_tail_count"], a["marginal_y_tail_count"])
            == (b["joint_count"], b["marginal_x_tail_count"], b["marginal_y_tail_count"]),
            f"{a} != {b}",
        )
        recorder.compare_number(
            f"{name}/{key}/x-rank",
            a["x_tail_endpoint"]["average_rank_cutoff"],
            b["x_tail_endpoint"]["average_rank_cutoff"],
            tolerance=1e-10,
        )
        recorder.compare_number(
            f"{name}/{key}/y-rank",
            a["y_tail_endpoint"]["average_rank_cutoff"],
            b["y_tail_endpoint"]["average_rank_cutoff"],
            tolerance=1e-10,
        )


def main() -> int:
    recorder = CheckRecorder()
    cargo = find_cargo()
    cargo_bin_dir = str(Path(cargo).parent)
    cargo_env = os.environ.copy()
    cargo_env["PATH"] = f"{cargo_bin_dir}{os.pathsep}{cargo_env.get('PATH', '')}"
    build = run_command(
        [cargo, "build", "--release"],
        log_path=ARTIFACTS / "cargo-build.log",
        timeout=240,
        env=cargo_env,
    )
    recorder.check("cargo-build-release", build.returncode == 0, build.stderr[-2000:])
    if build.returncode != 0:
        write_report(recorder, None, build.returncode)
        return 1

    test = run_command(
        [cargo, "test", "--release"],
        log_path=ARTIFACTS / "cargo-test.log",
        timeout=300,
        env=cargo_env,
    )
    recorder.check("cargo-test-release", test.returncode == 0, test.stderr[-3000:] + test.stdout[-3000:])

    binary = ROOT / "target" / "release" / "tail-dependence"
    scenarios = build_scenarios()
    benchmark: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="tail-acceptance-") as temporary:
        temp_root = Path(temporary)

        scenario_specs = [
            ("strong_duplicate_ties", ["--tail-count", "8"], "count", 8.0, "auto"),
            ("tiny_extreme_tail", ["--tail-count", "1"], "count", 1.0, "upper"),
            ("empty_sample", ["--tail-count", "2"], "count", 2.0, "auto"),
            ("independent_probability", ["--tail-count", "50"], "count", 50.0, "auto"),
            ("scale_change", ["--tail-count", "10"], "count", 10.0, "auto"),
        ]

        for scenario_name, budget_args, budget_kind, budget_value, focus in scenario_specs:
            records = scenarios[scenario_name]
            scenario_dir = temp_root / scenario_name
            scenario_dir.mkdir()
            full_path = scenario_dir / "full.jsonl"
            write_jsonl(full_path, records)

            expected = reference_report(records, budget_kind, budget_value, focus=focus)
            arguments = ["estimate", "--input", str(full_path), *budget_args, "--confidence", "0.95"]
            if focus != "auto":
                arguments.extend(["--focus", focus])
            actual = cli_json(binary, arguments)
            compare_to_reference(recorder, scenario_name, actual, expected)

            if scenario_name == "independent_probability":
                probability_actual = cli_json(
                    binary,
                    [
                        "estimate",
                        "--input",
                        str(full_path),
                        "--tail-probability",
                        "0.05",
                        "--confidence",
                        "0.95",
                    ],
                )
                recorder.check(
                    "independent/probability-budget-converts-to-k50",
                    probability_actual == actual,
                    "probability conversion did not match explicit count 50",
                )
                probability_expected = reference_report(records, "probability", 0.05)
                compare_to_reference(
                    recorder,
                    "independent_probability_q",
                    probability_actual,
                    probability_expected,
                )

            if scenario_name == "strong_duplicate_ties":
                chunks = chunk_records(records, [1, 2, 3, 7, 13, 29, 53, 101, 200, 37])
                chunk_paths = []
                for index, chunk in enumerate(chunks):
                    path = scenario_dir / f"chunk-{index:03d}.jsonl"
                    write_jsonl(path, chunk)
                    chunk_paths.append(str(path))
                chunked = cli_json(
                    binary,
                    ["estimate", *chunk_paths, *budget_args, "--confidence", "0.95"],
                )
                recorder.check("strong/chunk-count", len(chunks) >= 5, f"{len(chunks)} chunks")
                recorder.check("strong/full-vs-persistent-chunks-json", actual == chunked, "reports differ")
                compare_to_reference(recorder, "strong_chunked", chunked, expected)

                csv_path = scenario_dir / "strong.csv"
                complete_csv = [
                    record
                    for record in records
                    if record.get("x") is not None and record.get("y") is not None
                    and not (isinstance(record.get("x"), float) and math.isnan(record["x"]))
                    and not (isinstance(record.get("y"), float) and math.isnan(record["y"]))
                ]
                with csv_path.open("w", encoding="utf-8") as handle:
                    handle.write("x,y\n")
                    for record in complete_csv:
                        handle.write(f"{record['x']!r},{record['y']!r}\n")
                csv_actual = cli_json(
                    binary,
                    ["estimate", "--input", str(csv_path), "--format", "csv", *budget_args],
                )
                csv_expected = reference_report(complete_csv, budget_kind, budget_value)
                compare_to_reference(recorder, "strong_csv", csv_actual, csv_expected)

            if scenario_name == "scale_change":
                source_records = scenarios["scale_source"]
                source_path = scenario_dir / "source.jsonl"
                write_jsonl(source_path, source_records)
                source_actual = cli_json(
                    binary,
                    ["estimate", "--input", str(source_path), "--tail-count", "10"],
                )
                compare_rank_invariance(recorder, "strict-affine-scale-invariance", source_actual, actual)

        benchmark_process = run_command(
            [str(binary), "bench", "--records", "1000000", "--rounds", "3", "--tail-probability", "0.05"],
            log_path=ARTIFACTS / "benchmark.log",
            timeout=180,
        )
        if benchmark_process.returncode == 0:
            benchmark = json.loads(benchmark_process.stdout)
            (ARTIFACTS / "benchmark-report.json").write_text(
                json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            median = float(benchmark["median_rps"])
            recorder.check(
                "throughput-1m-records-per-second",
                median >= GATE_RPS,
                f"median_rps={median:.0f}",
            )
            recorder.check(
                "state-grows-with-active-rank-levels",
                int(benchmark["rounds"][-1]["active_rank_levels"]) < 400_000,
                json.dumps(benchmark["rounds"][-1]),
            )
        else:
            recorder.check(
                "benchmark-command",
                False,
                benchmark_process.stderr[-2000:] + benchmark_process.stdout[-2000:],
            )

    passed = not recorder.failures and test.returncode == 0 and benchmark is not None and float(benchmark["median_rps"]) >= GATE_RPS
    write_report(recorder, benchmark, 0 if passed else 1)

    print(f"\nAcceptance checks: {len(recorder.checks) - len(recorder.failures)}/{len(recorder.checks)} passed")
    if benchmark is not None:
        print(f"Benchmark median: {benchmark['median_rps']:,.0f} records/s")
    if recorder.failures:
        print("\nFailures:")
        for failure in recorder.failures:
            print(f"  - {failure}")
        return 1
    print("All acceptance checks passed.")
    return 0


def write_report(recorder: CheckRecorder, benchmark: dict[str, Any] | None, exit_code: int) -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exit_code": exit_code,
        "passed": exit_code == 0,
        "checks": recorder.checks,
        "failures": recorder.failures,
        "benchmark": benchmark,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    sys.exit(main())
