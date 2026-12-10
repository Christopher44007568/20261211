import unittest

from hardbox import (
    Box,
    Candidate,
    GroundTruth,
    ImageRecord,
    MiningConfig,
    TrainingBatch,
    mine,
)


def batch(*images: ImageRecord) -> TrainingBatch:
    return TrainingBatch(tuple(images))


class MiningPolicyTests(unittest.TestCase):
    def test_unlabeled_hard_negatives_cannot_displace_tiny_positive(self) -> None:
        labeled = ImageRecord(
            "tiny",
            (Candidate(Box(10, 10, 20, 20), 0.0),),
            (GroundTruth(Box(10, 10, 21, 21)),),
        )
        unlabeled = ImageRecord(
            "empty",
            tuple(
                Candidate(Box(0, 0, 500 + index, 500 + index), 8.0 + index)
                for index in range(20)
            ),
        )
        result = mine(
            batch(labeled, unlabeled),
            MiningConfig(negative_ratio=1, max_negatives_per_image=3),
        )
        self.assertIn(0, result.selected_indices)
        self.assertTrue(result.selected[0].tiny_target)
        self.assertEqual(result.stats.selected_positive_count, 1)
        self.assertEqual(result.stats.selected_negative_count, 1)

    def test_duplicate_negative_is_suppressed_without_dropping_positive(self) -> None:
        image = ImageRecord(
            "duplicates",
            (
                Candidate(Box(10, 10, 20, 20), -1.0),
                Candidate(Box(10, 10, 20, 20), 5.0),
                Candidate(Box(10, 10, 20, 20), 4.0),
            ),
            (GroundTruth(Box(10, 10, 20, 20)),),
        )
        result = mine(batch(image))
        self.assertEqual(result.matches[0].candidate_index, 1)
        self.assertEqual(result.selected_indices, (1,))
        self.assertEqual(result.suppressed_indices, (0, 2))

    def test_overlapping_positive_targets_are_both_preserved(self) -> None:
        image = ImageRecord(
            "crowded",
            (
                Candidate(Box(10, 10, 30, 30), 1.0),
                Candidate(Box(10, 10, 30, 30), 2.0),
            ),
            (
                GroundTruth(Box(10, 10, 30, 30)),
                GroundTruth(Box(10, 10, 30, 30)),
            ),
        )
        result = mine(batch(image), MiningConfig(duplicate_iou=0.5))
        self.assertEqual(result.selected_indices, (0, 1))
        self.assertEqual(result.stats.selected_positive_count, 2)
        self.assertEqual(result.suppressed_indices, ())

    def test_iou_threshold_is_never_silently_lowered(self) -> None:
        image = ImageRecord(
            "threshold",
            (Candidate(Box(0, 0, 10, 10), 1.0),),
            (GroundTruth(Box(0, 0, 10, 4)),),
        )
        strict = mine(batch(image), MiningConfig(positive_iou=0.5))
        permissive = mine(batch(image), MiningConfig(positive_iou=0.4))
        self.assertEqual(strict.matches, ())
        self.assertEqual(len(permissive.matches), 1)

    def test_mining_is_deterministic(self) -> None:
        image = ImageRecord(
            "negative",
            tuple(Candidate(Box(i, i, i + 10, i + 10), i / 10) for i in range(12)),
        )
        batch_value = batch(image)
        first = mine(batch_value)
        second = mine(batch_value)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
