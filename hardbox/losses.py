"""Small, dependency-free loss helpers with analytic local gradients."""

from __future__ import annotations

from math import exp, log1p

from .model import Box


def sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = exp(-value)
        return 1.0 / (1.0 + inverse)
    exponential = exp(value)
    return exponential / (1.0 + exponential)


def bce_with_logits(logit: float, target: float) -> tuple[float, float]:
    """Return binary cross entropy and d(loss)/d(logit)."""

    if target not in (0.0, 1.0):
        raise ValueError("target must be 0.0 or 1.0")
    loss = max(logit, 0.0) - logit * target + log1p(exp(-abs(logit)))
    grad = sigmoid(logit) - target
    return loss, grad


def smooth_l1_terms(
    prediction: Box,
    target: Box,
    scale: float | None = None,
) -> tuple[float, tuple[float, float, float, float]]:
    """Return smooth-L1 loss and its gradient with respect to prediction."""

    if scale is None:
        scale = max(target.width, target.height, 1.0)
    elif scale <= 0.0:
        raise ValueError("scale must be positive")

    values = (
        prediction.x1,
        prediction.y1,
        prediction.x2,
        prediction.y2,
    )
    targets = (target.x1, target.y1, target.x2, target.y2)
    loss = 0.0
    gradient: list[float] = []
    for value, expected in zip(values, targets):
        delta = (value - expected) / scale
        if abs(delta) < 1.0:
            loss += 0.5 * delta * delta
            local = delta
        else:
            loss += abs(delta) - 0.5
            local = 1.0 if delta > 0.0 else -1.0
        gradient.append(local / scale)
    return loss, (gradient[0], gradient[1], gradient[2], gradient[3])


def smooth_l1_box_loss(prediction: Box, target: Box) -> float:
    return smooth_l1_terms(prediction, target)[0]
