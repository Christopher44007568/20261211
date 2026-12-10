"""JSON-friendly conversion for batches and mining results."""

from __future__ import annotations

from typing import Any

from .model import (
    Box,
    Candidate,
    GroundTruth,
    ImageRecord,
    MiningConfig,
    MiningResult,
    TrainingBatch,
)


def box_to_list(box: Box) -> list[float]:
    return [box.x1, box.y1, box.x2, box.y2]


def box_from_list(values: list[float] | tuple[float, ...]) -> Box:
    if len(values) != 4:
        raise ValueError("box must contain exactly four coordinates")
    return Box(*(float(value) for value in values))


def config_from_dict(data: dict[str, Any] | None) -> MiningConfig:
    values = dict(data or {})
    allowed = {
        "positive_iou",
        "duplicate_iou",
        "tiny_area",
        "negative_ratio",
        "max_negatives_per_image",
        "box_loss_weight",
    }
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return MiningConfig(**values)


def batch_from_dict(data: dict[str, Any]) -> TrainingBatch:
    images = []
    for image_data in data.get("images", ()):
        candidates = tuple(
            Candidate(
                box=box_from_list(item["box"]),
                logit=float(item.get("logit", 0.0)),
                class_id=int(item.get("class_id", 0)),
            )
            for item in image_data.get("candidates", ())
        )
        ground_truths = tuple(
            GroundTruth(
                box=box_from_list(item["box"]),
                class_id=int(item.get("class_id", 0)),
            )
            for item in image_data.get("ground_truths", ())
        )
        images.append(
            ImageRecord(
                image_id=image_data["image_id"],
                candidates=candidates,
                ground_truths=ground_truths,
            )
        )
    return TrainingBatch(tuple(images))


def result_to_dict(result: MiningResult) -> dict[str, Any]:
    return {
        "selected_indices": list(result.selected_indices),
        "selected": [
            {
                "index": item.index,
                "image_index": item.image_index,
                "candidate_index": item.candidate_index,
                "image_id": item.image_id,
                "class_id": item.class_id,
                "matched_gt_index": item.matched_gt_index,
                "match_iou": item.match_iou,
                "tiny_target": item.tiny_target,
                "is_positive": item.is_positive,
            }
            for item in result.selected
        ],
        "matches": [
            {
                "candidate_index": item.candidate_index,
                "image_index": item.image_index,
                "gt_index": item.gt_index,
                "iou": item.iou,
                "tiny_target": item.tiny_target,
            }
            for item in result.matches
        ],
        "losses": list(result.losses),
        "classification_losses": list(result.classification_losses),
        "box_losses": list(result.box_losses),
        "grad_logits": list(result.grad_logits),
        "grad_boxes": [list(item) for item in result.grad_boxes],
        "suppressed_indices": list(result.suppressed_indices),
        "stats": {
            "candidate_count": result.stats.candidate_count,
            "ground_truth_count": result.stats.ground_truth_count,
            "matched_count": result.stats.matched_count,
            "selected_positive_count": result.stats.selected_positive_count,
            "selected_negative_count": result.stats.selected_negative_count,
            "suppressed_duplicate_count": result.stats.suppressed_duplicate_count,
            "scanned_pair_count": result.stats.scanned_pair_count,
            "engine": result.stats.engine,
        },
        "config": {
            "positive_iou": result.config.positive_iou,
            "duplicate_iou": result.config.duplicate_iou,
            "tiny_area": result.config.tiny_area,
            "negative_ratio": result.config.negative_ratio,
            "max_negatives_per_image": result.config.max_negatives_per_image,
            "box_loss_weight": result.config.box_loss_weight,
        },
    }
