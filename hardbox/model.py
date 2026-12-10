"""Immutable inputs, configuration, and output records for hard box mining."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Hashable, Iterable


def _require_finite(value: float, name: str) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True, slots=True)
class Box:
    """An axis-aligned box in image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            _require_finite(float(getattr(self, name)), name)
        if self.x2 < self.x1:
            raise ValueError("x2 must be greater than or equal to x1")
        if self.y2 < self.y1:
            raise ValueError("y2 must be greater than or equal to y1")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A predicted box with its pre-sigmoid objectness logit."""

    box: Box
    logit: float
    class_id: int = 0

    def __post_init__(self) -> None:
        _require_finite(float(self.logit), "logit")
        if not isinstance(self.class_id, int):
            raise TypeError("class_id must be an integer")


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """A labeled box used for one-to-one candidate matching."""

    box: Box
    class_id: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.class_id, int):
            raise TypeError("class_id must be an integer")


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """All finished-training-batch data for one image."""

    image_id: Hashable
    candidates: tuple[Candidate, ...] = ()
    ground_truths: tuple[GroundTruth, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "ground_truths", tuple(self.ground_truths))

    @property
    def is_unlabeled(self) -> bool:
        return not self.ground_truths


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """A completed batch; mining never mutates or resamples it."""

    images: tuple[ImageRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "images", tuple(self.images))
        seen: set[Hashable] = set()
        for image in self.images:
            if image.image_id in seen:
                raise ValueError(f"duplicate image_id {image.image_id!r}")
            seen.add(image.image_id)

    def __len__(self) -> int:
        return len(self.images)

    @property
    def candidate_count(self) -> int:
        return sum(len(image.candidates) for image in self.images)

    @property
    def ground_truth_count(self) -> int:
        return sum(len(image.ground_truths) for image in self.images)

    def iter_candidates(self) -> Iterable[tuple[int, int, Candidate]]:
        index = 0
        for image_index, image in enumerate(self.images):
            for candidate_index, candidate in enumerate(image.candidates):
                yield index, image_index, candidate
                index += 1


@dataclass(frozen=True, slots=True)
class MiningConfig:
    """Policy knobs shared by the reference and accelerated implementations."""

    positive_iou: float = 0.5
    duplicate_iou: float = 0.95
    tiny_area: float = 32.0 * 32.0
    negative_ratio: float = 3.0
    max_negatives_per_image: int | None = None
    box_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("positive_iou", "duplicate_iou"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {value!r}")
        if not isfinite(float(self.tiny_area)) or self.tiny_area < 0.0:
            raise ValueError("tiny_area must be finite and non-negative")
        if not isfinite(float(self.negative_ratio)) or self.negative_ratio < 0.0:
            raise ValueError("negative_ratio must be finite and non-negative")
        if (
            self.max_negatives_per_image is not None
            and self.max_negatives_per_image < 0
        ):
            raise ValueError("max_negatives_per_image must be non-negative")
        if not isfinite(float(self.box_loss_weight)) or self.box_loss_weight < 0.0:
            raise ValueError("box_loss_weight must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SelectedBox:
    """One selected candidate, identified by its stable flattened index."""

    index: int
    image_index: int
    candidate_index: int
    image_id: Hashable
    class_id: int
    matched_gt_index: int | None
    match_iou: float
    tiny_target: bool

    @property
    def is_positive(self) -> bool:
        return self.matched_gt_index is not None


@dataclass(frozen=True, slots=True)
class BoxMatch:
    """A one-to-one candidate/ground-truth match."""

    candidate_index: int
    image_index: int
    gt_index: int
    iou: float
    tiny_target: bool


@dataclass(frozen=True, slots=True)
class MiningStats:
    """Diagnostics that make identity failures easy to localize."""

    candidate_count: int
    ground_truth_count: int
    matched_count: int
    selected_positive_count: int
    selected_negative_count: int
    suppressed_duplicate_count: int
    scanned_pair_count: int
    engine: str


@dataclass(frozen=True, slots=True)
class MiningResult:
    """Canonical mining output.

    Every tuple is ordered by the selected candidate's flattened index. This is
    the identity contract used by :class:`hardbox.ExhaustivePairFilter` and
    :class:`hardbox.SweepPairFilter`.
    """

    selected: tuple[SelectedBox, ...]
    matches: tuple[BoxMatch, ...]
    losses: tuple[float, ...]
    classification_losses: tuple[float, ...]
    box_losses: tuple[float, ...]
    grad_logits: tuple[float, ...]
    grad_boxes: tuple[tuple[float, float, float, float], ...]
    suppressed_indices: tuple[int, ...]
    stats: MiningStats
    config: MiningConfig = field(repr=False)

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return tuple(item.index for item in self.selected)

    @property
    def total_loss(self) -> float:
        return sum(self.losses)

    @property
    def total_grad_logit(self) -> float:
        return sum(self.grad_logits)
