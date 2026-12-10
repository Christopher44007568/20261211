"""Stable float64 distillation mathematics.

All canonical computations use ``float64``.  The formulas here are the oracle
used by the acceptance checks and the NumPy fallback backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def as_float64(array: Any, name: str) -> np.ndarray:
    result = np.asarray(array, dtype=np.float64)
    if result.ndim == 0:
        raise ValueError(f"{name} must be at least one-dimensional")
    if not np.all(np.isfinite(result[np.isfinite(result) | np.isneginf(result)])):
        # Positive infinity and NaN are not valid teacher/student logits.
        if np.any(np.isnan(result)) or np.any(np.isposinf(result)):
            raise ValueError(f"{name} contains NaN or positive infinity")
    return np.ascontiguousarray(result, dtype=np.float64)


def temperature_value(temperature: float) -> float:
    value = float(temperature)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"temperature must be a finite positive number, got {temperature!r}")
    return value


def stable_softmax(logits: np.ndarray, temperature: float = 1.0, axis: int = -1) -> np.ndarray:
    """Compute ``softmax(logits / temperature)`` without temperature overflow.

    Centering each row before division is algebraically equivalent because
    ``softmax((z - max(z)) / T) = softmax(z / T)`` for positive ``T``.
    Negative-infinity teacher columns remain exact zero probabilities.
    """

    logits = np.asarray(logits, dtype=np.float64)
    temperature = temperature_value(temperature)
    maximum = np.max(logits, axis=axis, keepdims=True)
    centered = (logits - maximum) / temperature
    exponentials = np.exp(centered)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


def stable_log_softmax(logits: np.ndarray, temperature: float = 1.0, axis: int = -1) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    temperature = temperature_value(temperature)
    maximum = np.max(logits, axis=axis, keepdims=True)
    centered = (logits - maximum) / temperature
    log_sum_exp = np.log(np.sum(np.exp(centered), axis=axis, keepdims=True))
    return centered - log_sum_exp


@dataclass(frozen=True)
class KDLossResult:
    loss: float
    d_student_logits: np.ndarray
    student_probs: np.ndarray
    teacher_probs: np.ndarray
    log_student_probs: np.ndarray
    log_teacher_probs: np.ndarray


def kd_loss_and_logit_gradient(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float = 10.0,
) -> KDLossResult:
    """Return the temperature-scaled KD loss and derivative wrt student logits.

    The objective is

    ``T^2 * mean_i KL(softmax(z_s/T) || softmax(z_t/T))``.

    Its derivative with respect to the unnormalized student logits is
    ``T * (p_s - p_t) / N``.  The division by ``N`` is applied inside this
    function so the downstream matrix products accumulate a batch mean.
    """

    student = as_float64(student_logits, "student_logits")
    teacher = as_float64(teacher_logits, "teacher_logits")
    if student.shape != teacher.shape or student.ndim != 2:
        raise ValueError(
            "student_logits and teacher_logits must be two-dimensional arrays "
            f"with the same shape, got {student.shape} and {teacher.shape}"
        )
    if np.any(np.all(np.isneginf(teacher), axis=1)):
        raise ValueError("every teacher row needs at least one finite class logit")

    temperature = temperature_value(temperature)
    n_samples, n_classes = student.shape
    student_probs = stable_softmax(student, temperature, axis=1)
    teacher_probs = stable_softmax(teacher, temperature, axis=1)
    log_student = stable_log_softmax(student, temperature, axis=1)
    log_teacher = stable_log_softmax(teacher, temperature, axis=1)

    # Replace -infinity log probabilities only on zero-probability omitted
    # columns.  The mask prevents 0 * (-infinity) without clipping probabilities.
    positive_teacher = teacher_probs > 0.0
    safe_log_teacher = np.where(positive_teacher, log_teacher, 0.0)
    weighted_kl = teacher_probs * (safe_log_teacher - log_student)
    loss = float(temperature * temperature * np.mean(np.sum(weighted_kl, axis=1)))
    d_student = temperature * (student_probs - teacher_probs) / float(n_samples)
    return KDLossResult(
        loss=loss,
        d_student_logits=np.ascontiguousarray(d_student, dtype=np.float64),
        student_probs=student_probs,
        teacher_probs=teacher_probs,
        log_student_probs=log_student,
        log_teacher_probs=log_teacher,
    )


def assert_close_float64(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    absolute_tolerance: float = 1e-12,
    relative_l2_tolerance: float = 1e-6,
) -> dict[str, float]:
    """Compare two float arrays at the task's millionth relative threshold."""

    actual_array = np.asarray(actual, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)
    if actual_array.shape != expected_array.shape:
        raise AssertionError(f"shape mismatch: {actual_array.shape} != {expected_array.shape}")

    difference = np.abs(actual_array - expected_array)
    max_abs = float(np.max(difference)) if difference.size else 0.0
    actual_norm = float(np.linalg.norm(actual_array))
    expected_norm = float(np.linalg.norm(expected_array))
    difference_norm = float(np.linalg.norm(difference))
    relative_l2 = difference_norm / max(expected_norm, actual_norm, 1e-300)

    if relative_l2 > relative_l2_tolerance:
        raise AssertionError(
            f"relative L2 difference {relative_l2:.3e} exceeds "
            f"{relative_l2_tolerance:.0e}"
        )
    if not np.allclose(
        actual_array,
        expected_array,
        rtol=relative_l2_tolerance,
        atol=absolute_tolerance,
    ):
        raise AssertionError(
            f"elementwise parity failed: max_abs={max_abs:.3e}, "
            f"relative_l2={relative_l2:.3e}, atol={absolute_tolerance:.0e}, "
            f"rtol={relative_l2_tolerance:.0e}"
        )
    return {"max_abs": max_abs, "relative_l2": relative_l2}
