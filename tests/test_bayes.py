from __future__ import annotations

import math
import unittest

from asymmetric_bayes import (
    AsymmetricBayesianDecision,
    BinaryCosts,
    EvidenceAccumulator,
    merge_shards,
)
from asymmetric_bayes.errors import (
    DuplicateShardError,
    InvalidCostError,
    InvalidEvidenceError,
)
from asymmetric_bayes.reference import (
    DecimalDecisionReference,
    crossing_index,
    fixed_order_dataset,
    float_close,
)


COSTS = ((0.0, 3.0), (7.0, 0.0))
REVERSED_COSTS = ((0.0, 7.0), (3.0, 0.0))
TIE_COSTS = ((0.0, 2.0), (3.0, 0.0))


class CostBoundaryTests(unittest.TestCase):
    def test_default_boundary_and_tie_order(self) -> None:
        costs = BinaryCosts(TIE_COSTS)
        point = costs.switch_point(0.0)
        self.assertAlmostEqual(point.posterior_h1 or 0.0, 0.6, places=15)
        self.assertAlmostEqual(point.posterior_log_odds or 0.0, math.log(1.5), places=15)
        self.assertEqual(costs.choose_action(math.log(1.5)), (0, True))

        custom = BinaryCosts(TIE_COSTS, tie_order=("decide_h1", "decide_h0"))
        self.assertEqual(custom.choose_action(math.log(1.5)), (1, True))

    def test_decimal_threshold_tie_is_not_lost_to_one_ulp(self) -> None:
        default = AsymmetricBayesianDecision(COSTS, prior="0.7").result()
        custom = AsymmetricBayesianDecision(
            COSTS, prior="0.7", tie_order=("decide_h1", "decide_h0")
        ).result()
        self.assertTrue(default.tie)
        self.assertEqual(default.action, "decide_h0")
        self.assertTrue(custom.tie)
        self.assertEqual(custom.action, "decide_h1")

    def test_all_differential_signs_match_expected_costs(self) -> None:
        cases = [
            ((0, 3), (7, 0)),
            ((10, 0), (0, 10)),
            ((0, 3), (0, 0)),
            ((0, 0), (7, 0)),
            ((2, 5), (2, 0)),
            ((0, 0), (7, 3)),
            ((5, 2), (5, 2)),
        ]
        for matrix in cases:
            costs = BinaryCosts(matrix)
            for step in range(-100, 101):
                z = step / 20.0
                index, tied = costs.choose_action(z)
                expected = costs.expected_costs(z)
                if tied:
                    self.assertTrue(float_close(expected[0], expected[1]))
                self.assertEqual(expected[index], min(expected))

    def test_zero_differential_boundary_is_not_reversed(self) -> None:
        costs = BinaryCosts(((2.0, 5.0), (2.0, 0.0)))
        self.assertEqual(costs.choose_action(-100.0)[0], 1)
        self.assertEqual(costs.choose_action(0.0)[0], 1)
        self.assertEqual(costs.choose_action(-math.inf), (0, True))

        reverse = BinaryCosts(((2.0, 0.0), (2.0, 5.0)))
        self.assertEqual(reverse.choose_action(0.0)[0], 0)
        self.assertEqual(reverse.choose_action(math.inf)[0], 0)

    def test_invalid_cost_configuration(self) -> None:
        with self.assertRaises(InvalidCostError):
            BinaryCosts(((0.0, 1.0),))
        with self.assertRaises(InvalidCostError):
            BinaryCosts(((0.0, math.nan), (1.0, 0.0)))
        with self.assertRaises(InvalidCostError):
            BinaryCosts(COSTS, tie_order=("decide_h0", "other"))

    def test_positive_transform_preserves_action(self) -> None:
        base = AsymmetricBayesianDecision(COSTS, prior="0.5")
        base.update_llrs([0.2, 0.3])
        base_result = base.result()
        for scale in (1e-9, 1.0, 1e6, 1e12):
            transformed_costs = base.costs.transform(
                scale=scale, offset=7.0, state_offsets=(100.0, -200.0)
            )
            transformed = AsymmetricBayesianDecision(transformed_costs, prior="0.5")
            transformed.update_llrs([0.2, 0.3])
            result = transformed.result()
            additive = (
                7.0
                + base_result.posterior_h0 * 100.0
                + base_result.posterior_h1 * -200.0
            )
            self.assertEqual(result.action, base_result.action)
            self.assertTrue(
                float_close(
                    result.expected_cost,
                    scale * base_result.expected_cost + additive,
                    rel_tol=1e-8,
                    abs_tol=1e-9,
                )
            )


class DecisionSemanticsTests(unittest.TestCase):
    def test_zero_evidence_expected_cost(self) -> None:
        result = AsymmetricBayesianDecision(COSTS, prior="0.37").result()
        self.assertEqual(result.action, "decide_h0")
        self.assertTrue(float_close(result.expected_cost, 1.11, rel_tol=1e-12))
        self.assertTrue(float_close(result.expected_costs[1], 4.41, rel_tol=1e-12))

    def test_extreme_prior_is_not_clamped(self) -> None:
        low = AsymmetricBayesianDecision(COSTS, prior="1e-300").result()
        self.assertEqual(low.action, "decide_h0")
        self.assertTrue(float_close(low.expected_cost, 3e-300, rel_tol=1e-12))
        self.assertGreater(low.posterior_h1, 0.0)

        high = AsymmetricBayesianDecision(
            COSTS, prior_odds=(1, 10**300)
        ).result()
        self.assertEqual(high.action, "decide_h1")
        self.assertTrue(float_close(high.expected_cost, 7e-300, rel_tol=1e-12))
        self.assertGreater(high.posterior_h0, 0.0)

    def test_cost_reversal_changes_action(self) -> None:
        original = AsymmetricBayesianDecision(COSTS, prior="0.5").result()
        reversed_result = AsymmetricBayesianDecision(
            REVERSED_COSTS, prior="0.5"
        ).result()
        self.assertEqual(original.action, "decide_h0")
        self.assertEqual(reversed_result.action, "decide_h1")
        self.assertTrue(float_close(reversed_result.expected_cost, 1.5, rel_tol=1e-12))

    def test_missing_records_do_not_change_state(self) -> None:
        decision = AsymmetricBayesianDecision(COSTS, prior="0.5")
        accepted = decision.update_many(
            [
                None,
                {"missing": True},
                "0.2",
                {"llr": -0.1},
                {"log_likelihood_ratio": "0.3"},
                {"observed": False},
                {"observed": True, "llr": 0.0},
            ]
        )
        result = decision.result()
        self.assertEqual(accepted, 4)
        self.assertEqual(result.missing_count, 3)
        self.assertAlmostEqual(result.log_odds, 0.4, places=14)

    def test_identified_evidence_is_idempotent(self) -> None:
        decision = AsymmetricBayesianDecision(COSTS, prior_log_odds=0.0)
        accepted = decision.update_many(
            [
                {"evidence_id": "e1", "llr": 0.4},
                {"evidence_id": "e2", "llr": -0.2},
                {"evidence_id": "e1", "llr": 999.0},
            ]
        )
        self.assertEqual(accepted, 2)
        self.assertEqual(decision.duplicate_count, 1)
        self.assertAlmostEqual(decision.result().log_odds, 0.2, places=14)

    def test_evidence_representations(self) -> None:
        decision = AsymmetricBayesianDecision(COSTS, prior="0.5")
        accepted = decision.update_many(
            [
                (0.0, 0.2),
                {"log_likelihoods": [0.0, -0.1]},
                {"likelihoods": [1.0, math.exp(0.3)]},
            ]
        )
        self.assertEqual(accepted, 3)
        self.assertAlmostEqual(decision.result().log_odds, 0.4, places=14)

    def test_invalid_evidence(self) -> None:
        accumulator = EvidenceAccumulator()
        with self.assertRaises(InvalidEvidenceError):
            accumulator.update(float("nan"))
        with self.assertRaises(InvalidEvidenceError):
            accumulator.update({"likelihoods": [0.0, 0.0]})

    def test_infinite_evidence_does_not_poison_compensation(self) -> None:
        accumulator = EvidenceAccumulator()
        accumulator.update_llr(math.inf)
        accumulator.update_llr(1.0)
        accumulator.update_llr(-1.0)
        self.assertEqual(accumulator.log_odds, math.inf)
        self.assertEqual(accumulator.compensation, 0.0)
        self.assertEqual(accumulator.evidence_count, 3)

    def test_fixed_state_does_not_retain_evidence_values(self) -> None:
        decision = AsymmetricBayesianDecision(
            COSTS, deduplicate_evidence_ids=False
        )
        decision.update_llrs([0.1] * 10_000)
        summary = decision.state_summary()
        self.assertFalse(summary["evidence"]["history_retained"])
        self.assertEqual(decision.evidence_count, 10_000)
        self.assertNotIn("records", decision.__dict__)


class ShardAndParityTests(unittest.TestCase):
    def test_shard_order_replay_and_strict_mode(self) -> None:
        records = ["0.1", "-0.2", "0.3", "0.4", None, {"llr": -0.1}]
        shards = []
        for index, chunk in enumerate((records[:2], records[2:4], records[4:])):
            accumulator = EvidenceAccumulator(deduplicate_ids=False)
            accumulator.update_many(chunk)
            shards.append(accumulator.summary(f"shard-{index}"))

        one_pass = AsymmetricBayesianDecision(
            COSTS, prior="0.5", deduplicate_evidence_ids=False
        )
        one_pass.update_many(records)
        merged = merge_shards(shards, COSTS, prior="0.5")
        permuted = merge_shards(list(reversed(shards)), COSTS, prior="0.5")

        self.assertEqual(merged.result().action, one_pass.result().action)
        self.assertEqual(permuted.result().to_dict(), merged.result().to_dict())
        self.assertTrue(
            float_close(
                merged.result().expected_cost,
                one_pass.result().expected_cost,
                rel_tol=1e-12,
            )
        )

        replayed = merge_shards(shards + [shards[0]], COSTS, prior="0.5")
        self.assertEqual(replayed.duplicate_count, 1)
        self.assertEqual(replayed.result().action, merged.result().action)
        with self.assertRaises(DuplicateShardError):
            merge_shards(
                shards + [shards[0]],
                COSTS,
                prior="0.5",
                strict_duplicate_shards=True,
            )

    def test_fixed_order_matches_decimal_reference(self) -> None:
        records = fixed_order_dataset(n=24_000)
        llrs = [record for record in records if isinstance(record, str)]
        decision = AsymmetricBayesianDecision(
            COSTS, prior="0.5", deduplicate_evidence_ids=False
        )
        decision.update_many(records)
        result = decision.result()
        oracle = DecimalDecisionReference(precision=120).evaluate(
            llrs, costs=COSTS, prior="0.5"
        )
        self.assertEqual(result.action_index, oracle.action_index)
        self.assertTrue(
            float_close(result.expected_cost, oracle.expected_cost, rel_tol=1e-9)
        )
        self.assertTrue(float_close(result.log_odds, oracle.log_odds, rel_tol=1e-12))

    def test_fixed_order_shards_match_single_pass(self) -> None:
        records = fixed_order_dataset(n=12_000)
        boundaries = [0, 37, 1_000, 4_321, 9_000, len(records)]
        summaries = []
        for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            shard = EvidenceAccumulator(deduplicate_ids=False)
            shard.update_many(records[start:end])
            summaries.append(shard.summary(f"s-{index}"))
        summaries.append(EvidenceAccumulator(deduplicate_ids=False).summary("empty"))

        single = AsymmetricBayesianDecision(
            COSTS, prior="0.5", deduplicate_evidence_ids=False
        )
        single.update_many(records)
        merged = merge_shards(summaries, COSTS, prior="0.5")
        self.assertEqual(merged.result().action, single.result().action)
        self.assertTrue(
            float_close(
                merged.result().expected_cost,
                single.result().expected_cost,
                rel_tol=1e-12,
            )
        )
        self.assertEqual(merged.evidence_count, single.evidence_count)
        self.assertEqual(merged.missing_count, single.missing_count)

    def test_crossing_index_and_evidence_coordinate(self) -> None:
        llrs = ["0.2", "0.3", "0.4"]
        self.assertEqual(crossing_index(llrs, costs=COSTS, prior="0.5"), 2)
        decision = AsymmetricBayesianDecision(COSTS, prior="0.5")
        decision.update_many(llrs)
        result = decision.result()
        self.assertEqual(result.action, "decide_h1")
        self.assertTrue(
            float_close(
                result.switch.evidence_log_odds if result.switch else 0.0,
                math.log(7 / 3),
                rel_tol=1e-14,
            )
        )


if __name__ == "__main__":
    unittest.main()
