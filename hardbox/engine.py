"""Exhaustive reference and sparse candidate-pair engines.

Both engines return exactly the same eligible candidate/ground-truth pairs for
the same IoU threshold. Only the work used to discover those pairs differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .geometry import iou
from .model import Box, ImageRecord


CandidateGtHit = tuple[int, int, float]
CandidateCandidateHit = tuple[int, int, float]


@dataclass(frozen=True, slots=True)
class PairScan:
    """Eligible pairs plus the number of IoU evaluations used to find them."""

    candidate_gt: tuple[CandidateGtHit, ...]
    comparisons: int


@dataclass(frozen=True, slots=True)
class DuplicateScan:
    pairs: tuple[CandidateCandidateHit, ...]
    comparisons: int


class PairFilter(Protocol):
    name: str

    def scan_candidate_gt(
        self,
        image: ImageRecord,
        threshold: float,
    ) -> PairScan: ...

    def scan_candidate_duplicates(
        self,
        image: ImageRecord,
        threshold: float,
    ) -> DuplicateScan: ...


class ExhaustivePairFilter:
    """Reference implementation: compare every candidate with every box."""

    name = "exhaustive"

    def scan_candidate_gt(
        self,
        image: ImageRecord,
        threshold: float,
    ) -> PairScan:
        hits: list[CandidateGtHit] = []
        comparisons = 0
        for candidate_index, candidate in enumerate(image.candidates):
            for gt_index, ground_truth in enumerate(image.ground_truths):
                comparisons += 1
                if candidate.class_id != ground_truth.class_id:
                    continue
                overlap = iou(candidate.box, ground_truth.box)
                if overlap >= threshold:
                    hits.append((candidate_index, gt_index, overlap))
        return PairScan(tuple(hits), comparisons)

    def scan_candidate_duplicates(
        self,
        image: ImageRecord,
        threshold: float,
    ) -> DuplicateScan:
        hits: list[CandidateCandidateHit] = []
        comparisons = 0
        candidates = image.candidates
        for first in range(len(candidates)):
            for second in range(first + 1, len(candidates)):
                comparisons += 1
                if candidates[first].class_id != candidates[second].class_id:
                    continue
                overlap = iou(candidates[first].box, candidates[second].box)
                if overlap >= threshold:
                    hits.append((first, second, overlap))
        return DuplicateScan(tuple(hits), comparisons)


def _sweep_pair_indices(
    boxes: tuple[Box, ...],
    indices: tuple[int, ...],
) -> list[int]:
    return sorted(indices, key=lambda index: (boxes[index].x1, index))


class SweepPairFilter:
    """Exact sparse filter using an x-interval sweep.

    A pair with disjoint x intervals has IoU zero and can never pass a positive
    threshold. The sweep therefore skips only provably irrelevant pairs; it
    never relaxes the caller's IoU threshold.
    """

    name = "sweep"

    def scan_candidate_gt(
        self,
        image: ImageRecord,
        threshold: float,
    ) -> PairScan:
        if threshold <= 0.0:
            raise ValueError("threshold must be positive")
        candidates = image.candidates
        ground_truths = image.ground_truths
        if not candidates or not ground_truths:
            return PairScan((), 0)

        candidate_order = sorted(
            range(len(candidates)),
            key=lambda index: (candidates[index].box.x1, index),
        )
        gt_order = _sweep_pair_indices(
            tuple(item.box for item in ground_truths),
            tuple(range(len(ground_truths))),
        )

        hits: list[CandidateGtHit] = []
        comparisons = 0
        active: list[int] = []
        next_gt = 0
        for candidate_index in candidate_order:
            candidate = candidates[candidate_index]
            candidate_box = candidate.box
            while next_gt < len(gt_order):
                gt_index = gt_order[next_gt]
                if ground_truths[gt_index].box.x1 > candidate_box.x2:
                    break
                active.append(gt_index)
                next_gt += 1

            active = [
                gt_index
                for gt_index in active
                if ground_truths[gt_index].box.x2 >= candidate_box.x1
            ]
            for gt_index in active:
                ground_truth = ground_truths[gt_index]
                gt_box = ground_truth.box
                if candidate.class_id != ground_truth.class_id:
                    continue
                if candidate_box.y1 > gt_box.y2 or gt_box.y1 > candidate_box.y2:
                    continue
                comparisons += 1
                overlap = iou(candidate_box, gt_box)
                if overlap >= threshold:
                    hits.append((candidate_index, gt_index, overlap))
        return PairScan(tuple(hits), comparisons)

    def scan_candidate_duplicates(
        self,
        image: ImageRecord,
        threshold: float,
    ) -> DuplicateScan:
        if threshold <= 0.0:
            raise ValueError("threshold must be positive")
        candidates = image.candidates
        if len(candidates) < 2:
            return DuplicateScan((), 0)

        boxes = tuple(item.box for item in candidates)
        order = _sweep_pair_indices(boxes, tuple(range(len(candidates))))
        hits: list[CandidateCandidateHit] = []
        comparisons = 0
        active: list[int] = []
        for second in order:
            second_candidate = candidates[second]
            second_box = second_candidate.box
            active = [
                first
                for first in active
                if boxes[first].x2 >= second_box.x1
            ]
            for first in active:
                first_candidate = candidates[first]
                first_box = first_candidate.box
                if first_candidate.class_id != second_candidate.class_id:
                    continue
                if first_box.y1 > second_box.y2 or second_box.y1 > first_box.y2:
                    continue
                comparisons += 1
                overlap = iou(first_box, second_box)
                if overlap >= threshold:
                    pair = (first, second) if first < second else (second, first)
                    hits.append((pair[0], pair[1], overlap))
            active.append(second)
        return DuplicateScan(tuple(hits), comparisons)
