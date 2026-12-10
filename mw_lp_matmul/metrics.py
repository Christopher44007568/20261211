"""Numerical comparison metrics used by tests and the acceptance gate."""

from __future__ import annotations

from dataclasses import dataclass

import torch


NUMERICAL_TOLERANCE = 5.0e-3


@dataclass(frozen=True)
class ErrorMetrics:
    max_absolute_error: float
    normalized_max_error: float
    relative_frobenius_error: float
    element_count: int
    all_finite: bool

    def passed(self, tolerance: float = NUMERICAL_TOLERANCE) -> bool:
        return (
            self.all_finite
            and self.normalized_max_error < tolerance
            and self.relative_frobenius_error < tolerance
        )

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "max_absolute_error": self.max_absolute_error,
            "normalized_max_error": self.normalized_max_error,
            "relative_frobenius_error": self.relative_frobenius_error,
            "element_count": self.element_count,
            "all_finite": self.all_finite,
            "passed": self.passed(),
        }


def compare_tensors(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    tolerance: float = NUMERICAL_TOLERANCE,
) -> ErrorMetrics:
    """Compare two tensors using a scale-normalized maximum and Frobenius error.

    The normalized maximum divides the largest absolute difference by the larger
    peak magnitude of the two tensors.  This makes the ``5e-3`` contract
    meaningful across both unit-scale small layers and large K dot products.
    The raw maximum absolute error is also reported.
    """
    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch: {actual.shape} != {reference.shape}")

    element_count = int(reference.numel())
    if element_count == 0:
        return ErrorMetrics(0.0, 0.0, 0.0, 0, True)

    actual32 = actual.detach().float()
    reference32 = reference.detach().float()
    difference = (actual32 - reference32).abs()

    max_absolute = float(difference.max().item())
    peak_scale = max(
        float(reference32.abs().max().item()),
        float(actual32.abs().max().item()),
        1.0e-30,
    )
    normalized_max = max_absolute / peak_scale

    reference_norm = float(torch.linalg.vector_norm(reference32).item())
    difference_norm = float(torch.linalg.vector_norm(difference).item())
    relative_frobenius = difference_norm / max(reference_norm, 1.0e-30)
    all_finite = bool(torch.isfinite(actual32).all().item() and torch.isfinite(reference32).all().item())

    return ErrorMetrics(
        max_absolute_error=max_absolute,
        normalized_max_error=normalized_max,
        relative_frobenius_error=relative_frobenius,
        element_count=element_count,
        all_finite=all_finite,
    )
