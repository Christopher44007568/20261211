import unittest

import numpy as np
from scipy.sparse import issparse

from batch_ot import allocate, allocate_features
from batch_ot.costs import MaskedFeatureCost
from batch_ot.gradients import masked_feature_gradients
from batch_ot.reference import full_batch_transport, reference_assignment


def random_feature_case(seed: int, n: int, m: int, d: int, missing: float = 0.2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = rng.normal(size=(m, d))
    mask_x = rng.random((n, d)) >= missing
    mask_y = rng.random((m, d)) >= missing
    x[0, 0] = np.nan
    mask_x[0, 0] = False
    y[-1, -1] = np.nan
    mask_y[-1, -1] = False
    weights_a = rng.random(n) + 0.25
    weights_b = rng.random(m) + 0.25
    weights_a /= weights_a.sum()
    weights_b /= weights_b.sum()
    return x, y, mask_x, mask_y, weights_a, weights_b


class CorrectnessTests(unittest.TestCase):
    def test_small_known_transport_totals_and_cost(self):
        cost = np.array(
            [
                [0.0, 10.0, 3.0],
                [1.0, 0.0, 4.0],
                [7.0, 2.0, 0.0],
                [4.0, 8.0, 1.0],
            ]
        )
        a = np.full(4, 0.25)
        b = np.full(3, 1.0 / 3.0)
        result = allocate(cost=cost, weights_a=a, weights_b=b, canonicalize=False)
        reference = full_batch_transport(cost, a, b)

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.cost, reference.cost, delta=1e-12)
        self.assertAlmostEqual(result.cost, 2.0 / 3.0, delta=1e-10)
        np.testing.assert_allclose(result.row_totals, a, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.col_totals, b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            result.plan.toarray(), reference.plan.toarray(), rtol=1e-10, atol=1e-10
        )
        self.assertEqual(result.plan.nnz, 6)

    def test_random_unequal_sets_match_full_reference_and_gradients(self):
        for seed, n, m, d in [(11, 31, 23, 6), (12, 43, 29, 8)]:
            with self.subTest(seed=seed):
                x, y, mx, my, wa, wb = random_feature_case(seed, n, m, d)
                result = allocate_features(
                    x,
                    y,
                    mask_x=mx,
                    mask_y=my,
                    weights_a=wa,
                    weights_b=wb,
                    block_rows=7,
                    k_neighbors=10,
                    max_rounds=25,
                )
                provider = MaskedFeatureCost(x, y, mx, my)
                full_cost = provider.block_cost(0, n)
                reference = full_batch_transport(full_cost, wa, wb)

                relative_cost_error = abs(result.cost - reference.cost) / max(
                    1.0, abs(reference.cost)
                )
                self.assertLess(relative_cost_error, 1e-6)
                plan_error = np.max(
                    np.abs(result.plan.toarray() - reference.plan.toarray())
                ) / max(1.0, float(np.max(np.abs(reference.plan.toarray()))))
                self.assertLess(plan_error, 1e-6)
                np.testing.assert_allclose(result.row_totals, wa, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(result.col_totals, wb, rtol=1e-10, atol=1e-12)

                gx_ref, gy_ref = masked_feature_gradients(
                    reference.plan,
                    provider.x_observed,
                    provider.y_observed,
                    mx,
                    my,
                    normalize_common=True,
                )
                gx_error = np.max(np.abs(result.grad_x - gx_ref)) / max(
                    1.0, np.max(np.abs(gx_ref))
                )
                gy_error = np.max(np.abs(result.grad_y - gy_ref)) / max(
                    1.0, np.max(np.abs(gy_ref))
                )
                self.assertLess(gx_error, 1e-6)
                self.assertLess(gy_error, 1e-6)

    def test_gradient_matches_finite_difference_of_fixed_plan(self):
        x, y, mx, my, wa, wb = random_feature_case(21, 8, 6, 3, missing=0.1)
        result = allocate_features(
            x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb,
            block_rows=4, k_neighbors=6, canonicalize=False,
        )
        provider = MaskedFeatureCost(x, y, mx, my)
        p = result.plan.toarray()

        def value(xp: np.ndarray, yp: np.ndarray) -> float:
            changed = MaskedFeatureCost(xp, yp, mx, my)
            c = changed.block_cost(0, x.shape[0])
            return float(np.sum(p * c))

        eps = 1e-6
        for i, d in [(0, 0), (2, 1), (5, 2)]:
            xp = x.copy()
            xp[i, d] += eps
            xm = x.copy()
            xm[i, d] -= eps
            finite_diff = (value(xp, y) - value(xm, y)) / (2 * eps)
            self.assertAlmostEqual(finite_diff, result.grad_x[i, d], delta=2e-5)

        for j, d in [(0, 1), (3, 0), (5, 2)]:
            yp = y.copy()
            yp[j, d] += eps
            ym = y.copy()
            ym[j, d] -= eps
            finite_diff = (value(x, yp) - value(x, ym)) / (2 * eps)
            self.assertAlmostEqual(finite_diff, result.grad_y[j, d], delta=2e-5)

    def test_missing_nan_and_mask_are_equivalent_and_missing_gradients_zero(self):
        x, y, mx, my, wa, wb = random_feature_case(31, 10, 8, 4, missing=0.35)
        x_nan = x.copy()
        y_nan = y.copy()
        x_nan[~mx] = np.nan
        y_nan[~my] = np.nan

        by_mask = allocate_features(
            x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb, block_rows=4
        )
        by_nan = allocate_features(x_nan, y_nan, weights_a=wa, weights_b=wb, block_rows=4)
        np.testing.assert_allclose(by_mask.cost, by_nan.cost, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            by_mask.plan.toarray(), by_nan.plan.toarray(), rtol=1e-10, atol=1e-12
        )
        self.assertTrue(np.all(by_mask.grad_x[~mx] == 0.0))
        self.assertTrue(np.all(by_mask.grad_y[~my] == 0.0))

    def test_all_missing_pair_does_not_drop_samples(self):
        x = np.zeros((3, 2))
        y = np.zeros((4, 2))
        mx = np.ones((3, 2), dtype=bool)
        my = np.zeros((4, 2), dtype=bool)
        result = allocate_features(x, y, mask_x=mx, mask_y=my, block_rows=2)
        self.assertEqual(result.plan.shape, (3, 4))
        np.testing.assert_allclose(result.row_totals, np.full(3, 1 / 3), rtol=1e-12)
        np.testing.assert_allclose(result.col_totals, np.full(4, 0.25), rtol=1e-12)
        self.assertEqual(result.plan.nnz, 6)
        self.assertTrue(result.converged)

    def test_block_size_does_not_change_result(self):
        x, y, mx, my, wa, wb = random_feature_case(41, 18, 13, 5)
        plans = []
        costs = []
        for block_rows in [3, 6, 17]:
            result = allocate_features(
                x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb,
                block_rows=block_rows, k_neighbors=12,
            )
            plans.append(result.plan.toarray())
            costs.append(result.cost)
        for plan in plans[1:]:
            np.testing.assert_allclose(plan, plans[0], rtol=1e-10, atol=1e-12)
        for cost in costs[1:]:
            self.assertAlmostEqual(cost, costs[0], delta=1e-12)


class PermutationAndTieTests(unittest.TestCase):
    def test_feature_permutation_preserves_mapped_matching(self):
        x, y, mx, my, wa, wb = random_feature_case(51, 14, 11, 5)
        original = allocate_features(
            x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb, block_rows=5
        )
        rng = np.random.default_rng(99)
        pa = rng.permutation(x.shape[0])
        pb = rng.permutation(y.shape[0])
        shuffled = allocate_features(
            x[pa],
            y[pb],
            mask_x=mx[pa],
            mask_y=my[pb],
            weights_a=wa[pa],
            weights_b=wb[pb],
            block_rows=5,
        )
        inv_a = np.argsort(pa)
        inv_b = np.argsort(pb)
        mapped = shuffled.plan.toarray()[inv_a, :][:, inv_b]
        np.testing.assert_allclose(mapped, original.plan.toarray(), rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(shuffled.cost, original.cost, delta=1e-12)
        np.testing.assert_allclose(
            shuffled.grad_x[inv_a], original.grad_x, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            shuffled.grad_y[inv_b], original.grad_y, rtol=1e-10, atol=1e-12
        )

    def test_cost_tie_permutation_with_ids_preserves_edge_identities(self):
        cost = np.array(
            [
                [1.0, 1.0, 4.0, 9.0],
                [1.0, 1.0, 3.0, 8.0],
                [5.0, 2.0, 2.0, 7.0],
                [6.0, 3.0, 2.0, 6.0],
            ]
        )
        a = np.full(4, 0.25)
        b = np.full(4, 0.25)
        ids_a = [f"source-{i}" for i in range(4)]
        ids_b = [f"target-{j}" for j in range(4)]
        original = allocate(
            cost=cost, weights_a=a, weights_b=b, ids_a=ids_a, ids_b=ids_b,
            k_neighbors=4, max_rounds=10,
        )
        rng = np.random.default_rng(7)
        pa = rng.permutation(4)
        pb = rng.permutation(4)
        shuffled = allocate(
            cost=cost[np.ix_(pa, pb)],
            weights_a=a[pa],
            weights_b=b[pb],
            ids_a=[ids_a[i] for i in pa],
            ids_b=[ids_b[j] for j in pb],
            k_neighbors=4,
            max_rounds=10,
        )

        def identity_edges(result, row_ids, col_ids):
            table = result.edge_table()
            return sorted(
                (row_ids[int(i)], col_ids[int(j)], round(float(w), 12))
                for i, j, w in table
                if w > 1e-10
            )

        self.assertEqual(
            identity_edges(original, ids_a, ids_b),
            identity_edges(
                shuffled,
                [ids_a[i] for i in pa],
                [ids_b[j] for j in pb],
            ),
        )
        self.assertAlmostEqual(shuffled.cost, original.cost, delta=1e-12)

        # Every selected edge is globally cost-optimal for this unit problem.
        assignment = reference_assignment(cost)
        # Uniform probability marginals are the unit assignment divided by 4.
        self.assertAlmostEqual(original.cost * 4.0, assignment.cost, delta=1e-10)

    def test_repeated_runs_are_bitwise_deterministic(self):
        x, y, mx, my, wa, wb = random_feature_case(61, 12, 10, 4)
        first = allocate_features(x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb)
        second = allocate_features(x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb)
        self.assertEqual(first.edge_table().tolist(), second.edge_table().tolist())
        self.assertEqual(first.cost, second.cost)
        np.testing.assert_array_equal(first.grad_x, second.grad_x)
        np.testing.assert_array_equal(first.grad_y, second.grad_y)


class AccountingTests(unittest.TestCase):
    def test_sparse_plan_and_no_duplicate_weight(self):
        x, y, mx, my, wa, wb = random_feature_case(71, 20, 16, 5)
        result = allocate_features(x, y, mask_x=mx, mask_y=my, weights_a=wa, weights_b=wb)
        self.assertTrue(issparse(result.plan))
        self.assertLessEqual(result.plan.nnz, x.shape[0] + y.shape[0] - 1)
        self.assertAlmostEqual(float(result.edges[:, 2].sum()), 1.0, places=12)
        self.assertEqual(result.edges.shape[1], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
