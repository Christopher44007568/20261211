import unittest

from dcgn.errors import PlanError
from dcgn.model import GroupPlan, GroupSpec


class GroupPlanTests(unittest.TestCase):
    def test_balanced_partition_keeps_short_tail(self):
        plan = GroupPlan.from_num_groups(channels=7, num_groups=3)
        self.assertEqual(
            [(g.start, g.end, g.size) for g in plan.groups],
            [(0, 3, 3), (3, 5, 2), (5, 7, 2)],
        )
        self.assertEqual(plan.channel_group_index, (0, 0, 0, 1, 1, 2, 2))
        self.assertEqual(plan.empty_group_ids, ())

    def test_more_groups_than_channels_preserves_explicit_empty_groups(self):
        plan = GroupPlan.from_num_groups(channels=5, num_groups=8)
        self.assertEqual([g.size for g in plan.groups], [1, 1, 1, 1, 1, 0, 0, 0])
        self.assertEqual(plan.empty_group_ids, ("g0005", "g0006", "g0007"))
        self.assertEqual(plan.channel_group_index, (0, 1, 2, 3, 4))

    def test_explicit_empty_group_in_middle_has_stable_identity(self):
        plan = GroupPlan.from_sizes(
            channels=6,
            sizes=[2, 0, 3, 1],
            group_ids=["alpha", "empty-middle", "tail-family", "last"],
        )
        self.assertEqual(plan.by_id("empty-middle").size, 0)
        self.assertEqual(plan.empty_group_ids, ("empty-middle",))
        self.assertEqual(plan.channel_group_index, (0, 0, 2, 2, 2, 3))
        self.assertEqual(plan.index_of("tail-family"), 2)

    def test_overlap_and_gap_are_rejected(self):
        with self.assertRaises(PlanError):
            GroupPlan(
                channels=4,
                groups=(GroupSpec("a", 0, 2), GroupSpec("b", 1, 4)),
            )
        with self.assertRaises(PlanError):
            GroupPlan(
                channels=4,
                groups=(GroupSpec("a", 0, 1), GroupSpec("b", 2, 4)),
            )
        with self.assertRaises(PlanError):
            GroupPlan.from_sizes(4, [1, 1], ["a", "b"])

    def test_duplicate_identity_is_rejected(self):
        with self.assertRaises(PlanError):
            GroupPlan.from_sizes(3, [1, 2], ["same", "same"])


if __name__ == "__main__":
    unittest.main()
