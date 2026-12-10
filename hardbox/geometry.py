"""Bounding-box geometry used by every mining path."""

from __future__ import annotations

from .model import Box


def intersection_area(first: Box, second: Box) -> float:
    width = min(first.x2, second.x2) - max(first.x1, second.x1)
    if width <= 0.0:
        return 0.0
    height = min(first.y2, second.y2) - max(first.y1, second.y1)
    if height <= 0.0:
        return 0.0
    return width * height


def iou(first: Box, second: Box) -> float:
    intersection = intersection_area(first, second)
    if intersection <= 0.0:
        return 0.0
    union = first.area + second.area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def intervals_overlap(first: Box, second: Box) -> bool:
    return (
        first.x1 <= second.x2
        and second.x1 <= first.x2
        and first.y1 <= second.y2
        and second.y1 <= first.y2
    )
