#!/usr/bin/env python3
"""Differential acceptance suite for UID 5-0054."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymmetric_bayes import (  # noqa: E402
    AsymmetricBayesianDecision,
    EvidenceAccumulator,
    merge_shards,
)
from asymmetric_bayes.reference import (  # noqa: E402
    DecimalDecisionReference,
    crossing_index,
    fixed_order_dataset,
    float_close,
)


COSTS = ((0.0, 3.0), (7.0, 0.0))
REVERSED_COSTS = ((0.0, 7.0), (3.0, 0.0))
TIE_COSTS = ((0.0, 2.0), (3.0, 0.0))
CHECKS: list[dict[str, object]] = []


def check(name: str, condition: bool, detail: object = "") -> bool:
    passed = bool(condition)
    CHECKS.append({"name": name, "passed": passed, "detail": str(detail)[:4000]})
    print(("[PASS] " if passed else "[FAIL] ") + name)
    if not passed:
        print(f"       {detail}")
    return passed


def close(actual: float, expected: float, *, rel_tol: float = 1e-10) -> bool:
    return float_close(actual, expected, rel_tol=rel_tol, abs_tol=1e-300)


def compare(name: str, actual, reference) -> bool:
    ok = check(
        f"{name}.action",
        actual.action_index == reference.action_index,
        {"actual": actual.to_dict(), "reference": reference.to_dict()},
    )
    ok &= check(
        f"{name}.expected_cost",
        close(actual.expected_cost, reference.expected_cost),
        {"actual": actual.expected_cost, "reference": reference.expected_cost},
    )
    for index in range(2):
        ok &= check(
            f"{name}.expected_costs[{index}]",
            close(actual.expected_costs[index], reference.expected_costs[index]),
            {"actual": actual.expected_costs[index], "reference": reference.expected_costs[index]},
        )
    return ok


def check_zero_evidence(oracle: DecimalDecisionReference) -> None:
    result = AsymmetricBayesianDecision(COSTS, prior="0.37").result()
    reference = oracle.evaluate((), costs=COSTS, prior="0.37")
    compare("zero_evidence", result, reference)
    check("zero_evidence.action_h0", result.action == "decide_h0", result.action)
    check("zero_evidence.cost_1.11", close(result.expected_cost, 1.11, rel_tol=1e-12))
    check(
        "zero_evidence.switch_posterior_0.7",
        result.switch is not None and close(result.switch.posterior_h1 or 0.0, 0.7),
        result.switch.to_dict() if result.switch else None,
    )
    check(
        "zero_evidence.counts_zero",
        result.evidence_count == 0 and result.missing_count == 0,
        result.to_dict()["counts"],
    )


def check_extreme_priors(oracle: DecimalDecisionReference) -> None:
    low = AsymmetricBayesianDecision(COSTS, prior="1e-300").result()
    low_ref = oracle.evaluate((), costs=COSTS, prior="1e-300")
    compare("extreme_low", low, low_ref)
    check("extreme_low.action", low.action == "decide_h0", low.action)
    check(
        "extreme_low.cost_preserved",
        close(low.expected_cost, 3e-300, rel_tol=1e-12),
        low.expected_cost,
    )
    check(
        "extreme_low.posterior_positive",
        0.0 < low.posterior_h1 <= 1e-299,
        low.posterior_h1,
    )

    high = AsymmetricBayesianDecision(COSTS, prior_odds=(1, 10**300)).result()
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 160
        high_z = (Decimal(10) ** 300).ln()
    high_ref = oracle.evaluate((), costs=COSTS, prior_log_odds=high_z)
    compare("extreme_high", high, high_ref)
    check("extreme_high.action", high.action == "decide_h1", high.action)
    check(
        "extreme_high.cost_preserved",
        close(high.expected_cost, 7e-300, rel_tol=1e-12),
        high.expected_cost,
    )
    check(
        "extreme_high.posterior_positive",
        0.0 < high.posterior_h0 <= 1e-299,
        high.posterior_h0,
    )


def check_cost_reversal(oracle: DecimalDecisionReference) -> None:
    original = AsymmetricBayesianDecision(COSTS, prior="0.5").result()
    reversed_result = AsymmetricBayesianDecision(REVERSED_COSTS, prior="0.5").result()
    compare("cost_original", original, oracle.evaluate((), costs=COSTS, prior="0.5"))
    compare(
        "cost_reversed",
        reversed_result,
        oracle.evaluate((), costs=REVERSED_COSTS, prior="0.5"),
    )
    check(
        "cost_reversal.flips_action",
        original.action == "decide_h0" and reversed_result.action == "decide_h1",
        {"original": original.action, "reversed": reversed_result.action},
    )
    check(
        "cost_reversal.expected_cost_1.5",
        close(reversed_result.expected_cost, 1.5, rel_tol=1e-12),
        reversed_result.expected_cost,
    )
    check(
        "cost_reversal.all_costs_visible",
        len(reversed_result.expected_costs) == 2
        and all(math.isfinite(value) for value in reversed_result.expected_costs),
        reversed_result.expected_costs,
    )


def check_tie_order(oracle: DecimalDecisionReference) -> None:
    default = AsymmetricBayesianDecision(TIE_COSTS, prior="0.6").result()
    custom = AsymmetricBayesianDecision(
        TIE_COSTS, prior="0.6", tie_order=("decide_h1", "decide_h0")
    ).result()
    compare("tie_default", default, oracle.evaluate((), costs=TIE_COSTS, prior="0.6"))
    check("tie.detected", default.tie is True, default.to_dict())
    check(
        "tie.default_order_h0",
        default.action == "decide_h0",
        default.action,
    )
    check(
        "tie.custom_order_h1",
        custom.tie is True and custom.action == "decide_h1",
        custom.to_dict(),
    )
    check(
        "tie.costs_equal",
        default.expected_costs[0] == default.expected_costs[1],
        default.expected_costs,
    )
    check(
        "tie.order_reported",
        default.tie_order == ["decide_h0", "decide_h1"]
        and custom.tie_order == ["decide_h1", "decide_h0"],
        {"default": default.tie_order, "custom": custom.tie_order},
    )


def check_missing_and_idempotency(oracle: DecimalDecisionReference) -> None:
    plain = AsymmetricBayesianDecision(COSTS, prior="0.5")
    plain.update_many(["0.2", "-0.1", "0.3"])
    with_missing = AsymmetricBayesianDecision(COSTS, prior="0.5")
    accepted = with_missing.update_many(
        [
            None,
            {"missing": True},
            "0.2",
            {"observed": False},
            {"llr": "-0.1"},
            {"missing": True},
            {"log_likelihood_ratio": "0.3"},
        ]
    )
    result = with_missing.result()
    reference = oracle.evaluate(["0.2", "-0.1", "0.3"], costs=COSTS, prior="0.5")
    compare("missing", result, reference)
    check("missing.accepted", accepted == 3, accepted)
    check("missing.counted", result.missing_count == 4, result.to_dict()["counts"])
    check(
        "missing.state_matches_filtered",
        result.log_odds == plain.result().log_odds
        and result.action == plain.result().action,
        {"missing": result.log_odds, "plain": plain.result().log_odds},
    )

    id_decision = AsymmetricBayesianDecision(COSTS, prior_log_odds=0.0)
    accepted = id_decision.update_many(
        [
            {"evidence_id": "e1", "llr": 0.4},
            {"evidence_id": "e2", "llr": -0.2},
            {"evidence_id": "e3", "llr": 0.7},
            {"evidence_id": "e1", "llr": 999.0},
            {"evidence_id": "e2", "llr": -0.2},
        ]
    )
    id_ref = oracle.evaluate(
        ["0.4", "-0.2", "0.7"], costs=COSTS, prior_log_odds="0"
    )
    compare("evidence_id_idempotent", id_decision.result(), id_ref)
    check(
        "evidence_id.counts",
        accepted == 3
        and id_decision.duplicate_count == 2
        and id_decision.evidence_count == 3,
        id_decision.state_summary(),
    )
    check(
        "evidence_id.first_seen_wins",
        close(id_decision.result().log_odds, 0.9, rel_tol=1e-12),
        id_decision.result().log_odds,
    )


def check_fixed_order_and_shards(oracle: DecimalDecisionReference) -> None:
    records = fixed_order_dataset(n=24_000)
    llrs = [record for record in records if isinstance(record, str)]
    decision = AsymmetricBayesianDecision(
        COSTS, prior="0.5", deduplicate_evidence_ids=False
    )
    decision.update_many(records)
    result = decision.result()
    reference = oracle.evaluate(llrs, costs=COSTS, prior="0.5")
    compare("fixed_order_24k", result, reference)
    check(
        "fixed_order.log_odds_close",
        close(result.log_odds, reference.log_odds, rel_tol=1e-9),
        {"actual": result.log_odds, "reference": reference.log_odds},
    )

    boundaries = [0, 37, 1_000, 4_321, 9_000, 15_000, 21_000, len(records)]
    summaries = []
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        shard = EvidenceAccumulator(deduplicate_ids=False)
        shard.update_many(records[start:end])
        summaries.append(shard.summary(f"shard-{index:02d}"))
    summaries.append(EvidenceAccumulator(deduplicate_ids=False).summary("empty"))

    merged = merge_shards(summaries, COSTS, prior="0.5")
    merged_result = merged.result()
    compare("shard_merge", merged_result, reference)
    check(
        "shard_merge.matches_one_pass_action",
        merged_result.action == result.action,
        {"merged": merged_result.action, "single": result.action},
    )
    check(
        "shard_merge.matches_one_pass_cost",
        close(
            merged_result.expected_cost,
            result.expected_cost,
            rel_tol=1e-12,
        ),
        {"merged": merged_result.expected_cost, "single": result.expected_cost},
    )
    check(
        "shard_merge.counts",
        merged.evidence_count == decision.evidence_count
        and merged.missing_count == decision.missing_count,
        {"merged": merged.state_summary(), "single": decision.state_summary()},
    )

    rng = random.Random(540054)
    permuted = summaries[:]
    rng.shuffle(permuted)
    permuted_result = merge_shards(permuted, COSTS, prior="0.5").result().to_dict()
    check(
        "shard_merge.permutation_bitwise_equal",
        permuted_result == merged_result.to_dict(),
        {"permuted": permuted_result, "canonical": merged_result.to_dict()},
    )
    replayed = merge_shards(summaries + [summaries[0]], COSTS, prior="0.5")
    check(
        "shard_merge.replay_ignored",
        replayed.duplicate_count == 1
        and replayed.result().action == merged_result.action
        and close(
            replayed.result().expected_cost,
            merged_result.expected_cost,
            rel_tol=1e-12,
        ),
        replayed.state_summary(),
    )
    try:
        merge_shards(
            summaries + [summaries[0]],
            COSTS,
            prior="0.5",
            strict_duplicate_shards=True,
        )
        check("shard_merge.strict_replay_raises", False, "no exception")
    except Exception as exc:  # noqa: BLE001
        check(
            "shard_merge.strict_replay_raises",
            type(exc).__name__ == "DuplicateShardError",
            type(exc).__name__,
        )


def check_random_differential(oracle: DecimalDecisionReference) -> None:
    rng = random.Random(20261211)
    all_ok = True
    for case in range(120):
        cost = tuple(
            tuple(rng.randint(-20, 40) for _ in range(2)) for _ in range(2)
        )
        prior = f"{rng.uniform(0.000001, 0.999999):.15f}"
        llrs = [f"{rng.uniform(-3.0, 3.0):.16f}" for _ in range(rng.randrange(0, 40))]
        decision = AsymmetricBayesianDecision(cost, prior=prior)
        decision.update_many(llrs)
        actual = decision.result()
        reference = oracle.evaluate(llrs, costs=cost, prior=prior)
        actual_switch = actual.switch
        actual_boundary = (
            actual_switch.posterior_log_odds if actual_switch is not None else None
        )
        reference_boundary = reference.switch_log_odds
        switch_ok = (
            actual_boundary is None and reference_boundary is None
        ) or (
            actual_boundary is not None
            and reference_boundary is not None
            and math.isfinite(actual_boundary)
            and math.isfinite(reference_boundary)
            and close(actual_boundary, reference_boundary, rel_tol=1e-12)
        )
        evidence_boundary_ok = True
        if actual_boundary is not None and reference_boundary is not None:
            evidence_boundary_ok = close(
                actual_switch.evidence_log_odds or 0.0,
                reference_boundary - float(decision.prior_log_odds),
                rel_tol=1e-12,
            )
        ok = (
            actual.action_index == reference.action_index
            and close(actual.expected_cost, reference.expected_cost)
            and all(
                close(actual.expected_costs[index], reference.expected_costs[index])
                for index in range(2)
            )
            and switch_ok
            and evidence_boundary_ok
        )
        if not ok:
            all_ok = check(
                f"random_differential.case_{case}",
                False,
                {"cost": cost, "prior": prior, "actual": actual.to_dict(),
                 "reference": reference.to_dict()},
            )
    check("random_differential.120_cases", all_ok)


def check_transform() -> None:
    base = AsymmetricBayesianDecision(COSTS, prior="0.5")
    base.update_llrs([0.2, 0.3])
    base_result = base.result()
    all_ok = True
    for scale in (1e-9, 1.0, 1e6, 1e12):
        for state_offsets in ((0.0, 0.0), (100.0, -200.0)):
            costs = base.costs.transform(
                scale=scale, offset=7.0, state_offsets=state_offsets
            )
            transformed = AsymmetricBayesianDecision(costs, prior="0.5")
            transformed.update_llrs([0.2, 0.3])
            result = transformed.result()
            additive = (
                7.0
                + base_result.posterior_h0 * state_offsets[0]
                + base_result.posterior_h1 * state_offsets[1]
            )
            expected_cost = scale * base_result.expected_cost + additive
            ok = result.action == base_result.action and close(
                result.expected_cost, expected_cost, rel_tol=1e-8
            )
            all_ok &= check(
                f"transform.scale_{scale:g}.offsets_{state_offsets}",
                ok,
                {
                    "actual_action": result.action,
                    "expected_action": base_result.action,
                    "actual_cost": result.expected_cost,
                    "expected_cost": expected_cost,
                },
            )
    check("transform.action_invariant", all_ok)


def check_crossing() -> None:
    llrs = ["0.2", "0.3", "0.4"]
    index = crossing_index(llrs, costs=COSTS, prior="0.5")
    decision = AsymmetricBayesianDecision(COSTS, prior="0.5")
    decision.update_many(llrs)
    result = decision.result()
    check("crossing.index", index == 2, index)
    check("crossing.final_action", result.action == "decide_h1", result.action)
    check(
        "crossing.evidence_coordinate",
        result.switch is not None
        and close(
            result.switch.evidence_log_odds or 0.0,
            math.log(7 / 3),
            rel_tol=1e-12,
        ),
        result.switch.to_dict() if result.switch else None,
    )


def check_cli() -> None:
    with tempfile.TemporaryDirectory(prefix="bayes-accept-") as directory:
        path = Path(directory)
        config = path / "config.json"
        records = path / "records.jsonl"
        output = path / "report.json"
        config.write_text(
            json.dumps(
                {
                    "prior": "0.37",
                    "costs": COSTS,
                    "tie_order": ["decide_h0", "decide_h1"],
                }
            ),
            encoding="utf-8",
        )
        records.write_text(
            "\n".join(
                [
                    json.dumps({"llr": 0.2}),
                    json.dumps(None),
                    json.dumps({"missing": True}),
                    json.dumps({"log_likelihood_ratio": -0.1}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "asymmetric_bayes",
                "decide",
                "--config",
                str(config),
                "--input",
                str(records),
                "--output",
                str(output),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        check("cli.exit_zero", process.returncode == 0, process.stderr[-2000:])
        if process.returncode == 0:
            report = json.loads(output.read_text(encoding="utf-8"))
            result = report["result"]
            check("cli.action", result["action"] == "decide_h0", result)
            check(
                "cli.counts",
                result["counts"]["evidence"] == 2
                and result["counts"]["missing"] == 2,
                result["counts"],
            )
            check(
                "cli.strict_finite_json",
                json.dumps(report, allow_nan=False) is not None,
            )


def main() -> int:
    oracle = DecimalDecisionReference(precision=120)
    check_zero_evidence(oracle)
    check_extreme_priors(oracle)
    check_cost_reversal(oracle)
    check_tie_order(oracle)
    check_missing_and_idempotency(oracle)
    check_fixed_order_and_shards(oracle)
    check_random_differential(oracle)
    check_transform()
    check_crossing()
    check_cli()

    passed = sum(1 for item in CHECKS if item["passed"])
    report = {
        "uid": "5-0054",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "failed": len(CHECKS) - passed,
        "total": len(CHECKS),
        "all_passed": passed == len(CHECKS),
        "checks": CHECKS,
    }
    output = ROOT / "artifacts" / "acceptance-report.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nAcceptance: {passed}/{len(CHECKS)} checks passed")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
