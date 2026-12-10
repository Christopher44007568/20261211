import random
import unittest

from hardbox import (
    Box,
    Candidate,
    ExhaustivePairFilter,
    GroundTruth,
    ImageRecord,
    SweepPairFilter,
    TrainingBatch,
    mine,
)


def random_box(rng: random.Random, size: int = 200) -> Box:
    x1 = rng.randrange(size)
    y1 = rng.randrange(size)
    width = rng.randrange(0, 50)
    height = rng.randrange(0, 50)
    return Box(
        float(x1),
        float(y1),
        float(min(size, x1 + width)),
        float(min(size, y1 + height)),
    )


def random_batch(seed: int) -> TrainingBatch:
    rng = random.Random(seed)
    images = []
    for image_index in range(4):
        candidates = tuple(
            Candidate(
                box=random_box(rng),
                logit=rng.uniform(-6.0, 6.0),
                class_id=rng.randrange(3),
            )
            for _ in range(35)
        )
        ground_truths = tuple(
            GroundTruth(random_box(rng), rng.randrange(3))
            for _ in range(10)
        )
        images.append(
            ImageRecord(
                image_id=f"{seed}:{image_index}",
                candidates=candidates,
                ground_truths=ground_truths,
            )
        )
    return TrainingBatch(tuple(images))


class PairEngineParityTests(unittest.TestCase):
    def test_sparse_hits_equal_exhaustive_hits(self) -> None:
        exhaustive = ExhaustivePairFilter()
        sweep = SweepPairFilter()
        for seed in range(40):
            batch = random_batch(seed)
            for image in batch.images:
                for threshold in (0.05, 0.5, 0.75, 0.95):
                    reference = exhaustive.scan_candidate_gt(image, threshold)
                    accelerated = sweep.scan_candidate_gt(image, threshold)
                    self.assertEqual(
                        set(reference.candidate_gt),
                        set(accelerated.candidate_gt),
                        (seed, image.image_id, threshold),
                    )
                    reference_duplicates = exhaustive.scan_candidate_duplicates(
                        image, threshold
                    )
                    accelerated_duplicates = sweep.scan_candidate_duplicates(
                        image, threshold
                    )
                    self.assertEqual(
                        set(reference_duplicates.pairs),
                        set(accelerated_duplicates.pairs),
                        (seed, image.image_id, threshold),
                    )

    def test_every_result_identity_field_is_identical(self) -> None:
        for seed in range(80):
            batch = random_batch(seed)
            reference = mine(batch, engine="reference")
            accelerated = mine(batch, engine="sweep")
            self.assertEqual(reference.selected, accelerated.selected, seed)
            self.assertEqual(
                reference.selected_indices,
                accelerated.selected_indices,
                seed,
            )
            self.assertEqual(reference.matches, accelerated.matches, seed)
            self.assertEqual(reference.losses, accelerated.losses, seed)
            self.assertEqual(
                reference.classification_losses,
                accelerated.classification_losses,
                seed,
            )
            self.assertEqual(reference.box_losses, accelerated.box_losses, seed)
            self.assertEqual(
                reference.grad_logits,
                accelerated.grad_logits,
                seed,
            )
            self.assertEqual(reference.grad_boxes, accelerated.grad_boxes, seed)
            self.assertEqual(
                reference.suppressed_indices,
                accelerated.suppressed_indices,
                seed,
            )


if __name__ == "__main__":
    unittest.main()
