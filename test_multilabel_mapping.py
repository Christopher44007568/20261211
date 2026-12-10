import math
import unittest

from multilabel_mapping import (
    MultiLabelMapper,
    binary_sigmoid_gradients,
    reference_full_table,
    route_class_gradients,
    unmerged_reference,
)


class LabelIdentityTests(unittest.TestCase):
    def test_missing_and_explicit_negative_keep_distinct_identities(self):
        table = MultiLabelMapper(3).build(
            [
                (0, [1, None, 0]),
                (1, [0, None, None]),
                (2, [1, 0, None]),
            ]
        )

        self.assertEqual(tuple(table.class_mappings[0].sample_ids), (0, 1, 2))
        self.assertEqual(tuple(table.class_mappings[0].targets), (1, 0, 1))
        self.assertEqual(tuple(table.class_mappings[1].sample_ids), (2,))
        self.assertEqual(tuple(table.class_mappings[1].targets), (0,))
        self.assertEqual(tuple(table.class_mappings[2].sample_ids), (0,))
        self.assertEqual(tuple(table.class_mappings[2].targets), (0,))
        self.assertEqual(table.valid_counts(), (3, 1, 1))

    def test_all_negative_class_still_has_every_sample(self):
        table = MultiLabelMapper(2).build(
            [(3, [0, None]), (4, [0, 1]), (5, [0, None])]
        )

        self.assertEqual(tuple(table.class_mappings[0].sample_ids), (3, 4, 5))
        self.assertEqual(tuple(table.class_mappings[0].targets), (0, 0, 0))
        self.assertEqual(table.class_mappings[0].valid_count, 3)
        self.assertEqual(table.class_mappings[0].negative_count, 3)

    def test_row_without_valid_labels_is_retained_but_has_no_class_entries(self):
        table = MultiLabelMapper(2).build(
            [(7, [None, None]), (8, [1, None])]
        )

        self.assertEqual(tuple(table.sample_ids), (7, 8))
        self.assertEqual(table.class_mappings[0].valid_count, 1)
        self.assertEqual(table.class_mappings[1].valid_count, 0)
        self.assertEqual(tuple(table.class_mappings[0].sample_ids), (8,))
        self.assertEqual(table.valid_counts(), (1, 0))


class DeduplicationAndShardTests(unittest.TestCase):
    def test_duplicate_sample_enters_each_class_once(self):
        samples = [
            (9, [1, 0, None]),
            (9, [0, 1, 0]),
            (10, [1, 1, 0]),
            (10, [None, None, None]),
        ]
        table = MultiLabelMapper(3).build(samples, shard_ids=[0, 1, 0, 1])

        self.assertEqual(tuple(table.sample_ids), (9, 10))
        self.assertEqual(tuple(table.shard_ids), (0, 0))
        self.assertEqual(table.dropped_duplicate_count, 2)
        self.assertEqual(tuple(table.class_mappings[0].sample_ids), (9, 10))
        self.assertEqual(tuple(table.class_mappings[1].sample_ids), (9, 10))
        self.assertEqual(tuple(table.class_mappings[2].sample_ids), (10,))
        self.assertEqual(tuple(table.class_mappings[0].targets), (1, 1))
        self.assertEqual(tuple(table.class_mappings[1].targets), (0, 1))

    def test_feature_shards_merge_to_exact_full_table(self):
        shards = [
            [(0, [1, None]), (1, [0, 1])],
            [(2, [None, 0]), (0, [1, None])],
            [(3, [1, 0]), (1, [0, 1])],
        ]
        merged = MultiLabelMapper(2).merge_shards(shards)
        all_samples = [sample for shard in shards for sample in shard]
        reference = reference_full_table(all_samples, 2)

        self.assertEqual(tuple(merged.sample_ids), tuple(reference.sample_ids))
        self.assertEqual(merged.valid_counts(), reference.valid_counts())
        self.assertEqual(
            [tuple(mapping.sample_ids) for mapping in merged.class_mappings],
            [tuple(mapping.sample_ids) for mapping in reference.class_mappings],
        )
        self.assertEqual(merged.dropped_duplicate_count, 2)
        self.assertEqual(tuple(merged.shard_ids), (0, 0, 1, 2))


class GradientRoutingTests(unittest.TestCase):
    def test_segments_are_built_only_when_requested_for_one_shard(self):
        samples = [(0, [1]), (1, [0])]

        without_segments = MultiLabelMapper(1).build(samples)
        with_segments = MultiLabelMapper(1).build(
            samples, build_gradient_segments=True
        )

        self.assertEqual(without_segments.shard_segments, ())
        self.assertEqual(len(with_segments.shard_segments), 1)
        self.assertEqual(
            route_class_gradients(with_segments, 0, [0.2, 0.4]),
            {0: [0.2, 0.4]},
        )

    def test_non_contiguous_shard_positions_keep_distinct_gradient_slots(self):
        table = MultiLabelMapper(1).build(
            [(0, [1]), (1, [0]), (2, [1]), (3, [0])],
            shard_ids=[0, 1, 0, 1],
        )
        gradients = (10.0, 20.0, 30.0, 40.0)

        routed = route_class_gradients(table, 0, gradients)

        self.assertEqual(routed[0], [10.0, 30.0])
        self.assertEqual(routed[1], [20.0, 40.0])

    def test_gradient_segments_cover_full_table_without_identity_mismatch(self):
        table = MultiLabelMapper(2).merge_shards(
            [
                [(0, [1, None]), (1, [0, 1])],
                [(2, [1, 0]), (0, [0, None])],
                [(3, [None, 1]), (1, [1, 0])],
            ]
        )

        for class_id in range(2):
            count = table.class_mappings[class_id].valid_count
            gradients = tuple(
                float(class_id + 1) + 0.1 * index
                for index in range(count)
            )
            routed = route_class_gradients(table, class_id, gradients)
            rebuilt = []
            rebuilt_identities = []
            for segment in sorted(
                table.shard_segments,
                key=lambda item: (item.class_id, item.start),
            ):
                if segment.class_id != class_id:
                    continue
                positions = segment.positions or range(
                    segment.start, segment.stop
                )
                for offset, global_position in enumerate(positions):
                    self.assertEqual(
                        routed[segment.shard_id][offset],
                        gradients[global_position],
                    )
                    rebuilt.append(gradients[global_position])
                rebuilt_identities.extend(segment.sample_ids)

            self.assertEqual(
                tuple(rebuilt_identities),
                tuple(table.class_mappings[class_id].sample_ids),
            )
            self.assertTrue(
                all(
                    abs(actual - expected) <= 1e-12
                    for actual, expected in zip(rebuilt, gradients)
                )
            )

    def test_bce_gradient_is_mean_over_valid_labels_and_zero_for_empty_class(self):
        table = MultiLabelMapper(2).build(
            [(0, [1, None]), (1, [0, None]), (2, [1, None])]
        )
        logits = (1.0, -1.0, 2.0)
        gradients = binary_sigmoid_gradients(table, 0, logits)

        expected = tuple(
            (1.0 / (1.0 + math.exp(-logit)) - target) / 3.0
            for logit, target in zip(
                logits, table.class_mappings[0].targets
            )
        )
        self.assertEqual(len(gradients), 3)
        for actual, wanted in zip(gradients, expected):
            self.assertAlmostEqual(actual, wanted, places=15)
        self.assertEqual(binary_sigmoid_gradients(table, 1, ()), ())


class ParityTests(unittest.TestCase):
    def test_explicit_boolean_negative_and_positive_keep_target_values(self):
        table = MultiLabelMapper(2).build([(0, [False, True])])

        self.assertEqual(tuple(table.class_mappings[0].targets), (0,))
        self.assertEqual(tuple(table.class_mappings[1].targets), (1,))

    def test_invalid_shard_identifiers_are_rejected(self):
        with self.assertRaises(ValueError):
            MultiLabelMapper(1).build([(0, [1])], shard_ids=[-1])

    def test_shard_id_count_must_match_input_rows(self):
        with self.assertRaises(ValueError):
            MultiLabelMapper(1).build([(0, [1])], shard_ids=[0, 1])

    def test_fused_mapping_matches_unmerged_reference_for_random_tables(self):
        rng_seed = 1234567
        modulus = 2_147_483_647

        def next_random() -> int:
            nonlocal rng_seed
            rng_seed = (rng_seed * 48271) % modulus
            return rng_seed

        for _ in range(20):
            sample_count = 1 + next_random() % 40
            class_count = 1 + next_random() % 8
            samples = []
            for _ in range(sample_count):
                sample_id = next_random() % (sample_count * 2 // 3 + 1)
                labels = [
                    None
                    if next_random() % 3 == 0
                    else next_random() % 2
                    for _ in range(class_count)
                ]
                samples.append((sample_id, labels))

            fused = MultiLabelMapper(class_count).build(samples)
            identities, counts, targets = unmerged_reference(
                samples, class_count
            )

            self.assertEqual(
                tuple(tuple(mapping.sample_ids) for mapping in fused.class_mappings),
                identities,
            )
            self.assertEqual(fused.valid_counts(), counts)
            self.assertEqual(
                tuple(tuple(mapping.targets) for mapping in fused.class_mappings),
                targets,
            )

    def test_invalid_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            MultiLabelMapper(1).build([(0, [2])])


if __name__ == "__main__":
    unittest.main()
