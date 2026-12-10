"""Post-batch hard box mining with exact reference/sweep parity."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

from .engine import ExhaustivePairFilter, PairFilter, SweepPairFilter
from .geometry import iou
from .losses import bce_with_logits, sigmoid, smooth_l1_terms
from .model import (
    BoxMatch,
    Candidate,
    ImageRecord,
    MiningConfig,
    MiningResult,
    MiningStats,
    SelectedBox,
    TrainingBatch,
)


@dataclass(frozen=True, slots=True)
class _Match:
    candidate_index: int
    image_index: int
    gt_index: int
    iou: float
    tiny_target: bool
    gt_area: float


@dataclass(frozen=True, slots=True)
class _Loss:
    total: float
    classification: float
    box: float
    grad_logit: float
    grad_box: tuple[float, float, float, float]


class HardBoxMiner:
    """Mine positive and hard-negative boxes from a completed batch.

    The reference and accelerated engines differ only in how eligible
    candidate/ground-truth pairs are discovered. Matching, ranking, duplicate
    suppression, output ordering, losses, and gradients are shared.
    """

    def __init__(
        self,
        config: MiningConfig | None = None,
        pair_filter: PairFilter | None = None,
    ) -> None:
        self.config = config or MiningConfig()
        self.pair_filter = pair_filter or SweepPairFilter()

    @classmethod
    def reference(cls, config: MiningConfig | None = None) -> "HardBoxMiner":
        return cls(config=config, pair_filter=ExhaustivePairFilter())

    def mine(self, batch: TrainingBatch) -> MiningResult:
        config = self.config
        matches, matches_by_index, scanned_pairs = self._match(batch)
        selected, suppressed = self._select(batch, matches_by_index)
        selected.sort(key=lambda item: item.index)

        losses = [
            self._loss_for(batch, item, matches_by_index.get(item.index))
            for item in selected
        ]
        canonical_matches = tuple(
            BoxMatch(
                candidate_index=match.candidate_index,
                image_index=match.image_index,
                gt_index=match.gt_index,
                iou=match.iou,
                tiny_target=match.tiny_target,
            )
            for match in sorted(matches, key=lambda item: item.candidate_index)
        )
        selected_positive_count = sum(item.is_positive for item in selected)
        return MiningResult(
            selected=tuple(selected),
            matches=canonical_matches,
            losses=tuple(item.total for item in losses),
            classification_losses=tuple(item.classification for item in losses),
            box_losses=tuple(item.box for item in losses),
            grad_logits=tuple(item.grad_logit for item in losses),
            grad_boxes=tuple(item.grad_box for item in losses),
            suppressed_indices=tuple(sorted(suppressed)),
            stats=MiningStats(
                candidate_count=batch.candidate_count,
                ground_truth_count=batch.ground_truth_count,
                matched_count=len(matches),
                selected_positive_count=selected_positive_count,
                selected_negative_count=len(selected) - selected_positive_count,
                suppressed_duplicate_count=len(suppressed),
                scanned_pair_count=scanned_pairs,
                engine=self.pair_filter.name,
            ),
            config=config,
        )

    def _match(
        self,
        batch: TrainingBatch,
    ) -> tuple[list[_Match], dict[int, _Match], int]:
        config = self.config
        offsets = self._offsets(batch)
        matches: list[_Match] = []
        by_index: dict[int, _Match] = {}
        scanned_pairs = 0

        for image_index, image in enumerate(batch.images):
            scan = self.pair_filter.scan_candidate_gt(
                image, config.positive_iou
            )
            scanned_pairs += scan.comparisons
            hits_by_gt: dict[int, list[tuple[int, int, float]]] = {}
            for candidate_index, gt_index, overlap in scan.candidate_gt:
                hits_by_gt.setdefault(gt_index, []).append(
                    (candidate_index, gt_index, overlap)
                )

            gt_order = sorted(
                range(len(image.ground_truths)),
                key=lambda index: (
                    0
                    if image.ground_truths[index].box.area <= config.tiny_area
                    else 1,
                    image.ground_truths[index].box.area,
                    index,
                ),
            )
            used_candidates: set[int] = set()
            for gt_index in gt_order:
                choices = hits_by_gt.get(gt_index)
                if not choices:
                    continue
                choices.sort(
                    key=lambda hit: (
                        -hit[2],
                        -sigmoid(image.candidates[hit[0]].logit),
                        offsets[image_index] + hit[0],
                    )
                )
                for candidate_index, _, overlap in choices:
                    if candidate_index in used_candidates:
                        continue
                    used_candidates.add(candidate_index)
                    ground_truth = image.ground_truths[gt_index]
                    match = _Match(
                        candidate_index=offsets[image_index] + candidate_index,
                        image_index=image_index,
                        gt_index=gt_index,
                        iou=overlap,
                        tiny_target=ground_truth.box.area <= config.tiny_area,
                        gt_area=ground_truth.box.area,
                    )
                    matches.append(match)
                    by_index[match.candidate_index] = match
                    break
        return matches, by_index, scanned_pairs

    def _select(
        self,
        batch: TrainingBatch,
        matches_by_index: dict[int, _Match],
    ) -> tuple[list[SelectedBox], set[int]]:
        config = self.config
        offsets = self._offsets(batch)
        positives: list[tuple[tuple[float, ...], SelectedBox]] = []
        negatives: list[tuple[tuple[float, ...], int, Candidate, int]] = []

        for index, image_index, candidate in batch.iter_candidates():
            match = matches_by_index.get(index)
            if match is not None:
                selected = SelectedBox(
                    index=index,
                    image_index=image_index,
                    candidate_index=index - offsets[image_index],
                    image_id=batch.images[image_index].image_id,
                    class_id=candidate.class_id,
                    matched_gt_index=match.gt_index,
                    match_iou=match.iou,
                    tiny_target=match.tiny_target,
                )
                key = (
                    0.0 if match.tiny_target else 1.0,
                    match.gt_area,
                    float(match.gt_index),
                    -match.iou,
                    -sigmoid(candidate.logit),
                    float(index),
                )
                positives.append((key, selected))
                continue
            classification_loss, _ = bce_with_logits(candidate.logit, 0.0)
            key = (-classification_loss, -sigmoid(candidate.logit), float(index))
            negatives.append((key, image_index, candidate, index))

        positives.sort(key=lambda item: item[0])
        negatives.sort(key=lambda item: item[0])
        selected = [item[1] for item in positives]
        selected_by_image: dict[int, list[int]] = {}
        for item in selected:
            selected_by_image.setdefault(item.image_index, []).append(item.index)

        negative_limit = int(
            floor(config.negative_ratio * max(1, len(positives)) + 1e-12)
        )
        per_image_counts: dict[int, int] = {}
        suppressed: set[int] = set()
        selected_negative_count = 0
        for _, image_index, candidate, index in negatives:
            if selected_negative_count >= negative_limit:
                break
            if (
                config.max_negatives_per_image is not None
                and per_image_counts.get(image_index, 0)
                >= config.max_negatives_per_image
            ):
                continue
            if self._overlaps_selected(
                index,
                image_index,
                candidate,
                batch.images[image_index],
                selected_by_image,
                offsets[image_index],
            ):
                suppressed.add(index)
                continue
            selected_negative_count += 1
            per_image_counts[image_index] = per_image_counts.get(image_index, 0) + 1
            selected.append(
                SelectedBox(
                    index=index,
                    image_index=image_index,
                    candidate_index=index - offsets[image_index],
                    image_id=batch.images[image_index].image_id,
                    class_id=candidate.class_id,
                    matched_gt_index=None,
                    match_iou=0.0,
                    tiny_target=False,
                )
            )
            selected_by_image.setdefault(image_index, []).append(index)
        return selected, suppressed

    def _overlaps_selected(
        self,
        index: int,
        image_index: int,
        candidate: Candidate,
        image: ImageRecord,
        selected_by_image: dict[int, list[int]],
        offset: int,
    ) -> bool:
        config = self.config
        for other_index in selected_by_image.get(image_index, ()):
            other = image.candidates[other_index - offset]
            if other.class_id != candidate.class_id:
                continue
            if iou(candidate.box, other.box) >= config.duplicate_iou:
                return True
        return False

    def _loss_for(
        self,
        batch: TrainingBatch,
        selected: SelectedBox,
        match: _Match | None,
    ) -> _Loss:
        candidate = batch.images[selected.image_index].candidates[
            selected.candidate_index
        ]
        target = 1.0 if match is not None else 0.0
        classification, grad_logit = bce_with_logits(candidate.logit, target)
        box_loss = 0.0
        grad_box = (0.0, 0.0, 0.0, 0.0)
        if match is not None:
            ground_truth = batch.images[selected.image_index].ground_truths[
                match.gt_index
            ]
            local_loss, local_grad = smooth_l1_terms(
                candidate.box, ground_truth.box
            )
            weight = self.config.box_loss_weight
            box_loss = local_loss * weight
            grad_box = (
                local_grad[0] * weight,
                local_grad[1] * weight,
                local_grad[2] * weight,
                local_grad[3] * weight,
            )
        return _Loss(
            total=classification + box_loss,
            classification=classification,
            box=box_loss,
            grad_logit=grad_logit,
            grad_box=grad_box,
        )

    @staticmethod
    def _offsets(batch: TrainingBatch) -> list[int]:
        offsets: list[int] = []
        running = 0
        for image in batch.images:
            offsets.append(running)
            running += len(image.candidates)
        return offsets


def mine(
    batch: TrainingBatch,
    config: MiningConfig | None = None,
    engine: str = "sweep",
) -> MiningResult:
    """Convenience entry point for one post-batch mining pass."""

    if engine == "reference":
        miner = HardBoxMiner.reference(config)
    elif engine == "sweep":
        miner = HardBoxMiner(config, SweepPairFilter())
    else:
        raise ValueError("engine must be 'sweep' or 'reference'")
    return miner.mine(batch)
