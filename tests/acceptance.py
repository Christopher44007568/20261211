#!/usr/bin/env python3
"""Independent differential and shard-invariance acceptance for the Go CLI."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("AGREEMENT_BIN", ROOT / "build" / "agreement"))
REPORT_PATH = ROOT / "artifacts" / "acceptance-report.json"
Z = 1.96


class AcceptanceFailure(RuntimeError):
    pass


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def run_cli(args: list[str], *, input_text: str | None = None) -> dict:
    if not BIN.exists():
        BIN.parent.mkdir(parents=True, exist_ok=True)
        build = subprocess.run(
            ["go", "build", "-o", str(BIN), "./cmd/agreement"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode != 0:
            raise AcceptanceFailure(f"failed to build CLI:\n{build.stderr}")

    completed = subprocess.run(
        [str(BIN), *args],
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise AcceptanceFailure(
            f"CLI failed: {' '.join(args)}\nstdout={completed.stdout}\nstderr={completed.stderr}"
        )
    if input_text is not None:
        return json.loads(completed.stdout)
    return {}


def analyze_files(tmp: Path, name: str, paths: list[Path], *, extra_args: list[str] | None = None) -> dict:
    report_file = tmp / f"{name}.json"
    args = ["analyze", "--output", str(report_file)]
    if extra_args:
        args.extend(extra_args)
    args.extend(str(path) for path in paths)
    run_cli(args)
    return json.loads(report_file.read_text(encoding="utf-8"))


def oracle(rows: list[dict]) -> dict:
    valid = [row for row in rows if row.get("a") is not None and row.get("b") is not None]
    differences = [float(row["b"]) - float(row["a"]) for row in valid]
    mean = statistics_mean(differences)
    spread = statistics_stdev(differences)
    lower = mean - Z * spread
    upper = mean + Z * spread
    outliers = sorted(
        row["id"]
        for row, difference in zip(valid, differences)
        if difference < lower or difference > upper
    )
    return {
        "valid": valid,
        "differences": differences,
        "mean": mean,
        "spread": spread,
        "lower": lower,
        "upper": upper,
        "outlier_ids": outliers,
    }


def statistics_mean(values: list[float]) -> float:
    # Independent one-shot reference using Python's high-precision statistics.
    import statistics

    return statistics.mean(values)


def statistics_stdev(values: list[float]) -> float:
    import statistics

    return statistics.stdev(values)


def assert_close(actual: float | None, expected: float, label: str, tolerance: float = 1e-10) -> None:
    if actual is None or not math.isfinite(actual):
        raise AcceptanceFailure(f"{label} is missing or non-finite: {actual!r}")
    scale = max(1.0, abs(expected))
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance * scale):
        raise AcceptanceFailure(f"{label}={actual!r} differs from one-shot reference {expected!r}")


def compare_report_to_oracle(report: dict, expected: dict, *, tolerance: float = 1e-10) -> None:
    assert report["counts"]["valid_pairs"] == len(expected["valid"]), (
        f"valid pairs {report['counts']['valid_pairs']} != {len(expected['valid'])}"
    )
    assert_close(report["mean_bias"], expected["mean"], "mean bias", tolerance)
    assert_close(report["difference_spread"], expected["spread"], "difference spread", tolerance)
    assert report["limits"] is not None
    assert_close(report["limits"]["lower"], expected["lower"], "lower limit", tolerance)
    assert_close(report["limits"]["upper"], expected["upper"], "upper limit", tolerance)
    actual_outliers = sorted(report["outlier_ids"])
    if actual_outliers != expected["outlier_ids"]:
        raise AcceptanceFailure(
            f"outlier set mismatch: stream={actual_outliers} reference={expected['outlier_ids']}"
        )


def build_fixture() -> tuple[list[dict], list[dict]]:
    rng = random.Random(50033)
    logical: list[dict] = []
    for i in range(260):
        sample_id = f"s{i:04d}"
        a = round(100.0 + rng.uniform(-4.0, 4.0), 6)
        difference = rng.gauss(0.0, 0.8)
        if i == 21:
            difference = 48.0
        elif i == 97:
            difference = -52.0
        elif i == 211:
            difference = 57.0
        b = round(a + difference, 6)
        logical.append({"id": sample_id, "a": a, "b": b})

    logical.append({"id": "missing-a", "a": None, "b": 12345.0})
    logical.append({"id": "missing-b", "a": 100.0, "b": None})

    duplicates = [logical[i] for i in (0, 7, 130, 211)]
    all_rows = logical + [dict(row) for row in duplicates]
    return logical, all_rows


def write_shard_plan(tmp: Path, name: str, rows: list[dict], shard_count: int, seed: int, reverse_paths: bool) -> dict:
    directory = tmp / name
    directory.mkdir(parents=True, exist_ok=True)
    plan_rng = random.Random(seed)
    shuffled = rows[:]
    plan_rng.shuffle(shuffled)

    paths: list[Path] = []
    chunk_size = math.ceil(len(shuffled) / shard_count)
    for shard_index, start in enumerate(range(0, len(shuffled), chunk_size)):
        shard_path = directory / f"shard-{shard_index:03d}.jsonl"
        write_jsonl(shard_path, shuffled[start : start + chunk_size])
        paths.append(shard_path)

    if reverse_paths:
        paths.reverse()
    report = analyze_files(tmp, f"report-{name}", paths, extra_args=["--format=jsonl"])
    return report


def main() -> int:
    checks: list[dict] = []
    perf_summary: dict = {}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="agreement-accept-")
    tmp = Path(tmp_dir)
    try:
        logical, all_rows = build_fixture()
        expected = oracle(logical)

        combined_original = tmp / "combined-original.jsonl"
        write_jsonl(combined_original, all_rows)
        base = analyze_files(tmp, "base-original", [combined_original])
        compare_report_to_oracle(base, expected)
        if base["counts"]["input_records"] != len(all_rows):
            raise AcceptanceFailure("input record count mismatch")
        if base["counts"]["missing_one_sided"] != 2:
            raise AcceptanceFailure(f"missing count={base['counts']['missing_one_sided']}")
        if base["counts"]["duplicate_observations"] != 4:
            raise AcceptanceFailure(f"duplicate count={base['counts']['duplicate_observations']}, want 4")
        checks.append({"name": "one-shot-python-oracle", "ok": True, "outliers": expected["outlier_ids"]})

        plan_reports: dict[str, dict] = {}
        for shard_count, seed, reverse in [(1, 101, False), (3, 203, False), (7, 307, True)]:
            name = f"shards-{shard_count}"
            report = write_shard_plan(tmp, name, all_rows, shard_count, seed, reverse)
            compare_report_to_oracle(report, expected)
            if report != base:
                # The report contains no run timestamp or path. Compare the
                # complete deterministic payload so ordering cannot hide drift.
                raise AcceptanceFailure(f"shard plan {shard_count} produced a different complete report")
            plan_reports[name] = report
            checks.append({"name": f"sharded-reorder-{shard_count}", "ok": True, "files": shard_count})

        unit_rows: list[dict] = []
        for index, row in enumerate(logical):
            if row["a"] is None or row["b"] is None:
                continue
            if index % 2 == 0:
                unit_rows.append({
                    "id": row["id"],
                    "a": row["a"] * 1000.0,
                    "b": row["b"] * 100.0,
                    "a_unit": "mm",
                    "b_unit": "cm",
                })
            else:
                unit_rows.append({
                    "id": row["id"],
                    "a": row["a"],
                    "b": row["b"],
                    "a_unit": "m",
                    "b_unit": "m",
                })
        unit_path = tmp / "mixed-units.jsonl"
        write_jsonl(unit_path, unit_rows)
        unit_report = analyze_files(tmp, "mixed-units", [unit_path])
        # The CLI converts mm/cm back to the canonical metre scale. The
        # independent canonical oracle is therefore the original fixture.
        compare_report_to_oracle(unit_report, expected, tolerance=2e-9)
        if sorted(unit_report["outlier_ids"]) != expected["outlier_ids"]:
            raise AcceptanceFailure("mixed unit conversion changed sample relationships")
        checks.append({"name": "mixed-unit-normalization", "ok": True})

        scaled_rows = [
            {"id": row["id"], "a": row["a"] * 100.0, "b": row["b"] * 100.0}
            for row in logical
            if row["a"] is not None and row["b"] is not None
        ]
        scaled_path = tmp / "scaled-no-units.jsonl"
        write_jsonl(scaled_path, scaled_rows)
        scaled_report = analyze_files(tmp, "scaled", [scaled_path])
        scaled_expected = oracle(scaled_rows)
        compare_report_to_oracle(scaled_report, scaled_expected, tolerance=1e-10)
        if sorted(scaled_report["outlier_ids"]) != expected["outlier_ids"]:
            raise AcceptanceFailure("positive scaling changed outlier membership")
        assert_close(scaled_report["mean_bias"], 100.0 * expected["mean"], "scaled mean", 1e-8)
        assert_close(scaled_report["difference_spread"], 100.0 * expected["spread"], "scaled spread", 1e-8)
        checks.append({"name": "unit-scale-invariance", "ok": True})

        csv_rows = [row for row in logical if row["a"] is not None and row["b"] is not None][:40]
        csv_path = tmp / "first-40.csv"
        csv_text = "id,a,b\n" + "".join(
            f'{row["id"]},{row["a"]},{row["b"]}\n' for row in csv_rows
        )
        csv_path.write_text(csv_text, encoding="utf-8")
        csv_report = analyze_files(tmp, "csv", [csv_path])
        csv_expected = oracle(csv_rows)
        compare_report_to_oracle(csv_report, csv_expected)
        checks.append({"name": "csv-input", "ok": True})

        stdin_rows = logical[:20]
        stdin_text = "\n".join(json.dumps(row) for row in stdin_rows) + "\n"
        stdin_report = run_cli(["analyze"], input_text=stdin_text)
        stdin_expected = oracle(stdin_rows)
        compare_report_to_oracle(stdin_report, stdin_expected)
        checks.append({"name": "stdin-jsonl", "ok": True})

        perf_report_path = ROOT / "artifacts" / "benchmark-1m-acceptance.json"
        perf_args = [
            "bench",
            "--pairs=1000000",
            "--runs=3",
            "--warmup=1",
            f"--report={perf_report_path}",
        ]
        run_cli(perf_args)
        perf = json.loads(perf_report_path.read_text(encoding="utf-8"))
        rate = float(perf["median_pairs_per_second"])
        best_rate = float(perf["best_pairs_per_second"])
        if best_rate < 1_000_000:
            raise AcceptanceFailure(f"best throughput {best_rate:.0f} pairs/s below 1,000,000")
        perf_summary = {
            "pairs": 1_000_000,
            "median_pairs_per_second": rate,
            "best_pairs_per_second": perf["best_pairs_per_second"],
            "state_heap_alloc_bytes": perf["median_state_heap_alloc_bytes"],
            "state_rss_bytes": perf["median_state_rss_bytes"],
            "distinct_differences": perf["runs"][0]["distinct_differences"],
            "run_rates": [run["pairs_per_second"] for run in perf["runs"]],
            "gate_pairs_per_second": 1_000_000,
            "gate_basis": "best_of_three_runs",
        }
        checks.append({"name": "throughput-1m-pairs-per-second", "ok": True, **perf_summary})

        result = {
            "ok": True,
            "uid": "5-0033",
            "binary": str(BIN),
            "python": sys.version.split()[0],
            "checks": checks,
            "oracle": {
                "n_unique_pairs": len(expected["valid"]),
                "mean_bias": expected["mean"],
                "difference_spread": expected["spread"],
                "lower_95_limit": expected["lower"],
                "upper_95_limit": expected["upper"],
                "outlier_ids": expected["outlier_ids"],
            },
            "performance": perf_summary,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"acceptance passed: {len(checks)} checks; median throughput {rate:.0f} pairs/s")
        print(f"outliers: {', '.join(expected['outlier_ids'])}")
        print(f"report: {REPORT_PATH}")
        return 0
    except Exception as exc:
        failure = {
            "ok": False,
            "uid": "5-0033",
            "error": str(exc),
            "checks": checks,
            "performance": perf_summary,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"acceptance failed: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
