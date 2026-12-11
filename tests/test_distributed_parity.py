import unittest
from array import array

from dcgn import (
    AffineParameters,
    DistributedGroupNorm,
    GroupPlan,
    build_nodes,
    sample_partition,
    spatial_partition,
    whole_machine_reference,
    compare_batch_result,
)

try:  # Support both ``python -m unittest discover -s tests`` and package mode.
    from .support import make_activation
except ImportError:  # pragma: no cover - discovery layout fallback
    from support import make_activation


class DistributedParityTests(unittest.TestCase):
    def run_distributed(
        self,
        plan,
        n,
        s,
        x,
        dout,
        affine,
        shards,
        kernel="native",
        parallel=True,
        batch_id="batch",
    ):
        nodes = build_nodes(shards, x, plan, s, dout)
        coordinator = DistributedGroupNorm(plan, affine, kernel=kernel, parallel=parallel)
        result = coordinator.run_batch(batch_id, nodes, n, s)
        reference = whole_machine_reference(x, plan, n, s, affine, dout)
        mismatches = compare_batch_result(result, reference, tolerance=1e-9)
        self.assertEqual(mismatches, [], msg="; ".join(mismatches))
        return result, reference

    def test_equal_groups_spatial_cross_node_family(self):
        n, c, s = 4, 8, 32
        x, dout, affine = make_activation(101, n, c, s)
        plan = GroupPlan.from_num_groups(c, 4)
        shards = spatial_partition(["node-a", "node-b", "node-c", "node-d"], n, s, [9, 7, 8, 8])
        result, _ = self.run_distributed(plan, n, s, x, dout, affine, shards)
        self.assertEqual(result.coverage_checks["node_count"], 4)
        for sample in range(n):
            for group in plan.groups:
                self.assertEqual(result.stats_for(sample, group.group_id).count, group.size * s)

    def test_short_last_group_and_uneven_node_shards(self):
        n, c, s = 3, 7, 32
        x, dout, affine = make_activation(102, n, c, s)
        plan = GroupPlan.from_num_groups(c, 3)
        self.assertEqual([g.size for g in plan.groups], [3, 2, 2])
        shards = spatial_partition(["n0", "n1", "n2", "n3"], n, s, [10, 7, 9, 6])
        result, reference = self.run_distributed(plan, n, s, x, dout, affine, shards)
        last = plan.groups[-1]
        for sample in range(n):
            stats = result.stats_for(sample, last.group_id)
            self.assertEqual(stats.count, last.size * s)
            self.assertAlmostEqual(stats.mean, reference.family_stats[(sample, last.group_id)].mean, places=12)

    def test_explicit_empty_group_is_retained_not_merged(self):
        n, c, s = 2, 6, 12
        x, dout, affine = make_activation(103, n, c, s)
        plan = GroupPlan.from_sizes(
            c,
            sizes=[2, 0, 4],
            group_ids=["active-a", "empty-middle", "active-b"],
        )
        shards = spatial_partition(["n0", "n1", "n2"], n, s, [4, 5, 3])
        result, reference = self.run_distributed(plan, n, s, x, dout, affine, shards)
        self.assertEqual(result.empty_group_ids, ("empty-middle",))
        for sample in range(n):
            empty_stats = result.stats_for(sample, "empty-middle")
            self.assertEqual(empty_stats.count, 0)
            self.assertEqual(empty_stats.mean, 0.0)
            self.assertIn((sample, "empty-middle"), reference.family_stats)

    def test_more_groups_than_channels_keeps_all_trailing_empty_ids(self):
        n, c, s = 2, 5, 16
        x, dout, affine = make_activation(104, n, c, s)
        plan = GroupPlan.from_num_groups(c, 8)
        shards = spatial_partition(["n0", "n1"], n, s)
        result, _ = self.run_distributed(plan, n, s, x, dout, affine, shards)
        self.assertEqual(len(result.empty_group_ids), 3)
        for group_id in result.empty_group_ids:
            for sample in range(n):
                self.assertEqual(result.stats_for(sample, group_id).count, 0)

    def test_sample_partition_and_member_count_change_match_machine(self):
        n, c, s = 6, 8, 18
        x, dout, affine = make_activation(105, n, c, s)
        plan = GroupPlan.from_num_groups(c, 4)
        sample_shards = sample_partition(["a", "b", "c"], n, s, [2, 3, 1])
        result_sample, _ = self.run_distributed(
            plan, n, s, x, dout, affine, sample_shards, batch_id="sample-topology"
        )

        spatial_two = spatial_partition(["member-1", "member-2"], n, s)
        result_two, _ = self.run_distributed(
            plan, n, s, x, dout, affine, spatial_two, batch_id="spatial-two"
        )
        spatial_four = spatial_partition(["member-1", "member-2", "member-3", "member-4"], n, s)
        result_four, _ = self.run_distributed(
            plan, n, s, x, dout, affine, spatial_four, batch_id="spatial-four"
        )
        self.assertLess(
            max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(result_two.output, result_four.output)),
            1e-10,
        )
        self.assertEqual(
            result_sample.group_identity_order, result_four.group_identity_order
        )

    def test_node_submission_order_does_not_change_result(self):
        n, c, s = 3, 6, 20
        x, dout, affine = make_activation(106, n, c, s)
        plan = GroupPlan.from_num_groups(c, 3)
        shards = spatial_partition(["node-a", "node-b", "node-c"], n, s, [6, 8, 6])
        first_nodes = build_nodes(shards, x, plan, s, dout)
        second_nodes = list(reversed(build_nodes(shards, x, plan, s, dout)))
        coordinator = DistributedGroupNorm(plan, affine, kernel="native", parallel=False)
        first = coordinator.run_batch("order", first_nodes, n, s)
        second = coordinator.run_batch("order-reversed", second_nodes, n, s)
        self.assertEqual(list(first.output), list(second.output))
        self.assertEqual(list(first.gamma_grad), list(second.gamma_grad))
        self.assertEqual(list(first.beta_grad), list(second.beta_grad))

    def test_group_identities_keep_distinct_statistics(self):
        n, c, s = 1, 6, 8
        x = array("d")
        # Channels 0-1 belong to group 0, 2-3 to group 1, 4-5 to group 2.
        for channel in range(c):
            value = float(1 + 10 * (channel // 2))
            x.extend([value] * s)
        dout = array("d", [1.0] * (n * c * s))
        affine = AffineParameters(
            array("d", [1.0] * c),
            array("d", [0.0] * c),
        )
        plan = GroupPlan.from_sizes(c, [2, 2, 2], ["family-zero", "family-ten", "family-hundred"])
        shards = spatial_partition(["only-node"], n, s)
        result, _ = self.run_distributed(plan, n, s, x, dout, affine, shards)
        self.assertAlmostEqual(result.stats_for(0, "family-zero").mean, 1.0)
        self.assertAlmostEqual(result.stats_for(0, "family-ten").mean, 11.0)
        self.assertAlmostEqual(result.stats_for(0, "family-hundred").mean, 21.0)
        # Every channel has a nonzero upstream gradient because normalized values
        # are zero for constant groups and d_beta is the upstream sum.
        self.assertTrue(all(value == s for value in result.beta_grad))

    def test_pure_python_kernel_matches_reference(self):
        n, c, s = 2, 6, 10
        x, dout, affine = make_activation(107, n, c, s)
        plan = GroupPlan.from_num_groups(c, 3)
        shards = spatial_partition(["p0", "p1"], n, s, [4, 6])
        result, _ = self.run_distributed(
            plan, n, s, x, dout, affine, shards, kernel="pure", parallel=False
        )
        self.assertEqual(result.coverage_checks["kernel"], "dcgn-pure-python-1.0")


if __name__ == "__main__":
    unittest.main()
