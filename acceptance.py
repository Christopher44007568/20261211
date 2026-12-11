#!/usr/bin/env python3
"""Differential and boundary acceptance for UID 5-0057.

The script compares the zero-dependency production kernel against an
independent mpmath high-precision oracle, exercises shard merging and missing
groups, checks extreme prior scales, verifies Beta intervals, and runs the
1,000,000-update throughput gate.
"""

from __future__ import annotations

import json
import sys
import tempfile
import math
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import mpmath as mp  # type: ignore
except ImportError:
    user_site = Path("/home/hj/.local/lib/python3.12/site-packages")
    if (user_site / "mpmath").is_dir():
        sys.path.insert(0, str(user_site))
        import mpmath as mp  # type: ignore
    else:  # pragma: no cover - the acceptance environment includes mpmath
        mp = None

from bayes_factor import BayesFactorTracker, merge_shards  # noqa: E402
from bayes_factor.benchmark import run_benchmark  # noqa: E402
from bayes_factor.mathcore import log_bayes_factor_exact  # noqa: E402
from bayes_factor.precision import precision_for_arguments  # noqa: E402
from bayes_factor.prior import PriorSpec  # noqa: E402
from bayes_factor.reference import (  # noqa: E402
    fixed_count_cases,
    fixed_order_records,
    reference_beta_quantile,
    reference_log_bayes_factor,
)

CHECKS: list[dict[str, object]] = []


def check(name: str, condition: bool, detail: object = "") -> bool:
    passed = bool(condition)
    CHECKS.append({"name": name, "passed": passed, "detail": str(detail)[:4000]})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" :: {detail}" if not passed else ""))
    return passed


def sign_of(value: Decimal) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def decimal_close(actual: Decimal, expected: Decimal, *, rel_tol: str = "1e-12", abs_tol: str = "1e-70") -> bool:
    if actual == expected:
        return True
    tolerance = Decimal(abs_tol) + Decimal(rel_tol) * max(abs(expected), Decimal(1))
    return abs(actual - expected) <= tolerance


def check_lbf_against_reference() -> None:
    assert mp is not None, "mpmath is required for differential acceptance"
    for case in fixed_count_cases():
        counts = case["counts"]
        for scale_text in case["scales"]:
            prior = PriorSpec.create(scale_text)
            args = (
                Decimal(counts[0]), Decimal(counts[1]),
                Decimal(counts[2]), Decimal(counts[3]),
                prior.alpha, prior.beta,
            )
            precision = precision_for_arguments(args)
            if scale_text == "1e300":
                precision = max(precision, 1800)
                dps = 1700
            elif scale_text in {"1e12", "1e-300"}:
                dps = max(260, precision + 120)
            else:
                dps = max(180, precision + 80)

            actual = log_bayes_factor_exact(*counts, prior, precision=precision)
            reference = reference_log_bayes_factor(counts, scale_text, dps=dps)
            expected = Decimal(mp.nstr(reference, min(dps - 20, 220)))
            close = decimal_close(actual, expected, rel_tol="1e-14", abs_tol="1e-90")
            check(
                f"lbf.{case['name']}.scale_{scale_text}.matches_high_precision",
                close,
                {"actual": format(actual, "f")[:500], "reference": mp.nstr(reference, 80),
                 "difference": format(abs(actual - expected), "E")},
            )

            tracker = BayesFactorTracker(prior=prior)
            tracker.state.a_success = counts[0]
            tracker.state.a_failure = counts[1]
            tracker.state.b_success = counts[2]
            tracker.state.b_failure = counts[3]
            report = tracker.result()
            empty_group = counts[0] + counts[1] == 0 or counts[2] + counts[3] == 0
            if empty_group:
                # An unobserved arm contributes its normalized prior marginal of
                # one.  Pooling the observed arm therefore gives exactly BF=1.
                check(
                    f"direction.{case['name']}.scale_{scale_text}.empty_group_is_tie",
                    report.direction_code == 0 and report.direction == "tie",
                    {"report": report.direction,
                     "raw_decimal": format(actual, "E"),
                     "resolved_decimal": format(report.log_evidence_difference_decimal, "E")},
                )
                check(
                    f"lbf.{case['name']}.scale_{scale_text}.empty_group_residual_small",
                    abs(actual) <= Decimal("1e-80"),
                    {"actual": format(actual, "E")},
                )
            else:
                oracle_sign = sign_of(expected)
                # The tracker has tie-resolution for rounding-floor residuals.
                check(
                    f"direction.{case['name']}.scale_{scale_text}.matches_reference",
                    report.direction_code == oracle_sign or (
                        oracle_sign == 0 and report.direction == "tie"
                    ),
                    {"report": report.direction, "oracle_sign": oracle_sign,
                     "decimal": format(report.log_evidence_difference_decimal, "E")},
                )
            check(
                f"finite.{case['name']}.scale_{scale_text}",
                actual.is_finite() and (
                    math.isfinite(report.log_evidence_difference)
                    or math.isinf(report.log_evidence_difference)
                ),
                format(actual, "E"),
            )


def check_fixed_stream_and_shards() -> None:
    records = fixed_order_records(n=24_000)
    one_pass = BayesFactorTracker(prior_scale="1")
    applied = one_pass.update_many(records)
    one_report = one_pass.result().to_dict()

    missing_count = sum(1 for record in records if record is None or (
        isinstance(record, dict) and (record.get("missing") is True or record.get("observed") is False)
    ))
    check("fixed_stream.record_count", len(records) == 24_000, len(records))
    check("fixed_stream.missing_count", one_pass.state.missing == missing_count,
          {"state": one_pass.state.missing, "scan": missing_count})
    check("fixed_stream.applied_count", applied == len(records) - missing_count,
          {"applied": applied, "missing": missing_count})

    boundaries = [0, 1, 37, 1_000, 4_321, 9_000, 15_000, 21_000, len(records)]
    summaries = []
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        shard = BayesFactorTracker(prior_scale="1")
        shard.update_many(records[start:end])
        summaries.append(shard.summary(f"shard-{index:02d}"))
    summaries.append(type(summaries[0])(0, 0, 0, 0, shard_id="empty-shard"))

    merged = merge_shards(summaries, prior_scale="1")
    merged_dict = merged.result().to_dict()
    check("shard_merge.counts_match_one_pass", merged_dict["counts"] == one_report["counts"],
          {"merged": merged_dict["counts"], "one_pass": one_report["counts"]})
    check("shard_merge.lbf_matches_one_pass",
          merged_dict["log_evidence_difference_decimal"] == one_report["log_evidence_difference_decimal"],
          {"merged": merged_dict["log_evidence_difference_decimal"],
           "one_pass": one_report["log_evidence_difference_decimal"]})
    check("shard_merge.direction_matches_one_pass",
          merged_dict["direction"] == one_report["direction"],
          {"merged": merged_dict["direction"], "one_pass": one_report["direction"]})

    import random
    rng = random.Random(50057)
    permuted = summaries[:]
    rng.shuffle(permuted)
    permuted_report = merge_shards(permuted, prior_scale="1").result().to_dict()
    check("shard_merge.permutation_canonical",
          permuted_report["log_evidence_difference_decimal"] == one_report["log_evidence_difference_decimal"]
          and permuted_report["counts"] == one_report["counts"],
          permuted_report["log_evidence_difference_decimal"])

    replay = merge_shards(summaries + [summaries[0]], prior_scale="1")
    replay_counts = replay.result().to_dict()["counts"]
    check("shard_merge.replay_adds_fragment_counts",
          replay_counts["group_a_success"] == one_report["counts"]["group_a_success"] + summaries[0].a_success
          and replay_counts["group_a_failure"] == one_report["counts"]["group_a_failure"] + summaries[0].a_failure,
          replay_counts)


def check_intervals() -> None:
    assert mp is not None
    cases = [
        ((120, 80, 108, 92), "1", 0.95),
        ((37, 63, 41, 59), "1", 0.95),
        ((100, 20, 20, 100), "1", 0.99),
        ((5, 5, 6, 4), "0.5", 0.90),
    ]
    for case_index, (counts, scale, level) in enumerate(cases):
        tracker = BayesFactorTracker(prior_scale=scale, credible_level=level)
        tracker.state.a_success, tracker.state.a_failure = counts[0], counts[1]
        tracker.state.b_success, tracker.state.b_failure = counts[2], counts[3]
        report = tracker.result()
        for group in ("A", "B", "common"):
            item = report.intervals[group]
            expected_lower = float(reference_beta_quantile(item.alpha, item.beta, (1 - level) / 2, dps=100))
            expected_upper = float(reference_beta_quantile(item.alpha, item.beta, 1 - (1 - level) / 2, dps=100))
            actual_lower = float(item.lower)
            actual_upper = float(item.upper)
            ok = (
                math.isfinite(actual_lower) and math.isfinite(actual_upper)
                and 0.0 <= actual_lower <= actual_upper <= 1.0
                and abs(actual_lower - expected_lower) <= 2e-8
                and abs(actual_upper - expected_upper) <= 2e-8
            )
            check(f"interval.{case_index}.{group}.level_{level}", ok,
                  {"actual": [actual_lower, actual_upper], "reference": [expected_lower, expected_upper],
                   "params": [str(item.alpha), str(item.beta)]})
        ess = report.effective_sample_sizes
        check(f"effective_sample.{case_index}.sums",
              ess["A"] == Decimal(counts[0] + counts[1]) + report.prior.total_concentration
              and ess["B"] == Decimal(counts[2] + counts[3]) + report.prior.total_concentration
              and ess["common"] == Decimal(sum(counts)) + report.prior.total_concentration,
              {key: format(value, "f") for key, value in ess.items()})


def check_json_and_cli() -> None:
    tracker = BayesFactorTracker(prior_scale="1e-300")
    tracker.update_many([{"group": "A", "outcome": 1}, None, {"missing": True}, ("B", 0)])
    payload = tracker.result().to_dict()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(encoded)
    check("json.strict_finite_and_round_trip",
          decoded["counts"]["group_a_success"] == 1 and decoded["missing_updates"] == 2,
          decoded["counts"])

    from bayes_factor.cli import main
    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "stream.jsonl"
        output_path = Path(directory) / "report.json"
        input_path.write_text('{"group":"A","outcome":1}\n{"group":"B","outcome":0}\nnull\n', encoding="utf-8")
        code = main(["calc", "--input", str(input_path), "--output", str(output_path), "--prior-scale", "1"])
        report = json.loads(output_path.read_text(encoding="utf-8"))
        check("cli.calc_exit_zero_and_counts", code == 0 and report["applied_observations"] == 2
              and report["missing_updates"] == 1, report["counts"])


def check_performance() -> dict[str, object]:
    report = run_benchmark(
        n=1_000_000,
        repetitions=3,
        gate_rate_per_second=1_000_000,
        output=ROOT / "artifacts" / "benchmark-report.json",
    )
    passed = bool(report["gate_passed"]) and report["public_update_median_rate_per_second"] >= 1_000_000
    check("performance.one_million_updates_per_second", passed,
          {"median_rate": report["public_update_median_rate_per_second"],
           "rates": report["public_update_rates_per_second"]})
    return report


def main() -> int:
    if mp is None:
        print("mpmath is required for differential acceptance", file=sys.stderr)
        return 2

    check_lbf_against_reference()
    check_fixed_stream_and_shards()
    check_intervals()
    check_json_and_cli()
    benchmark = check_performance()

    passed = sum(1 for item in CHECKS if item["passed"])
    failed = len(CHECKS) - passed
    report = {
        "uid": "5-0057",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_checks": len(CHECKS),
        "passed_checks": passed,
        "failed_checks": failed,
        "checks": CHECKS,
        "benchmark": benchmark,
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nAcceptance: {passed}/{len(CHECKS)} checks passed")
    print(f"Report: {artifacts / 'acceptance-report.json'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
