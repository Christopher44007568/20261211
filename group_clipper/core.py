"""Single-group clipping mathematics and the deterministic serial reference."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .groups import GroupStepRecord, ParamGroup

DEFAULT_CHUNK_ELEMENTS = 16_384


def operation_id_for(step: int, group_id: str) -> str:
    digest = hashlib.sha256(f"{step}\0{group_id}".encode("utf-8")).hexdigest()[:16]
    safe_group = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in group_id)[:48]
    return f"s{step:06d}-{safe_group}-{digest}"


def stable_group_norm(
    arrays: Iterable[np.ndarray],
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> float:
    """Compute an L2 norm without squaring tiny values into zero.

    The maximum absolute value is used as a scale.  Accumulation happens in
    ``longdouble`` over bounded chunks, so groups containing values around
    ``1e-300`` retain their group-scale norm.  No full-size temporary square
    or scaled array is required.
    """

    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")

    array_list = list(arrays)
    max_abs = 0.0
    for array in array_list:
        array = np.asarray(array)
        if array.size:
            max_abs = max(max_abs, float(np.max(np.abs(array))))

    if max_abs == 0.0:
        return 0.0
    if not math.isfinite(max_abs):
        raise FloatingPointError("group gradient or parameter norm contains a non-finite scale")

    total_squares = np.longdouble(0.0)
    scale = np.longdouble(max_abs)

    for array in array_list:
        flat = np.asarray(array).reshape(-1)
        for start in range(0, flat.size, chunk_elements):
            chunk = flat[start : start + chunk_elements]
            scaled = chunk.astype(np.longdouble, copy=False) / scale
            total_squares += np.sum(scaled * scaled, dtype=np.longdouble)

    return float(scale * np.sqrt(total_squares))


def clip_coefficient(pre_norm: float, max_norm: float) -> float:
    """Return the group-wide scale for the standard global-norm clip rule."""

    if max_norm < 0.0:
        raise ValueError("max_norm must be non-negative")
    if max_norm == 0.0:
        return 0.0
    if pre_norm <= max_norm:
        return 1.0
    return float(max_norm / pre_norm)


def apply_clip_coefficient(gradients: Sequence[np.ndarray], coefficient: float) -> None:
    for gradient in gradients:
        np.multiply(gradient, coefficient, out=gradient)


def chunked_sgd_update(
    parameters: Sequence[np.ndarray],
    gradients: Sequence[np.ndarray],
    learning_rate: float,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> None:
    """Apply ``parameter -= learning_rate * gradient`` with bounded chunks."""

    if learning_rate == 0.0:
        return

    for parameter, gradient in zip(parameters, gradients):
        if parameter.size == 0:
            continue
        if parameter.ndim == 0:
            parameter -= learning_rate * gradient
            continue

        row_size = max(1, int(parameter.size // parameter.shape[0]))
        chunk_rows = max(1, min(int(parameter.shape[0]), chunk_elements // row_size))
        for start in range(0, int(parameter.shape[0]), chunk_rows):
            stop = min(start + chunk_rows, int(parameter.shape[0]))
            parameter[start:stop] -= learning_rate * gradient[start:stop]


@dataclass(frozen=True)
class PlannedGroupStep:
    """Durable plan used by recovery to replay one group step identically."""

    step: int
    group_id: str
    operation_id: str
    pre_gradient_norm: float
    parameter_norm_before: float
    coefficient: float
    learning_rate: float
    max_norm: float

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "step": self.step,
            "group_id": self.group_id,
            "operation_id": self.operation_id,
            "pre_gradient_norm": self.pre_gradient_norm,
            "parameter_norm_before": self.parameter_norm_before,
            "coefficient": self.coefficient,
            "learning_rate": self.learning_rate,
            "max_norm": self.max_norm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float | int | str]) -> "PlannedGroupStep":
        return cls(**data)  # type: ignore[arg-type]


def plan_group_step(
    group: ParamGroup,
    step: int,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> PlannedGroupStep:
    pre_norm = stable_group_norm(group.grads, chunk_elements)
    parameter_before = stable_group_norm(group.params, chunk_elements)
    coefficient = clip_coefficient(pre_norm, group.max_norm)
    return PlannedGroupStep(
        step=step,
        group_id=group.group_id,
        operation_id=operation_id_for(step, group.group_id),
        pre_gradient_norm=pre_norm,
        parameter_norm_before=parameter_before,
        coefficient=coefficient,
        learning_rate=group.learning_rate,
        max_norm=group.max_norm,
    )


def apply_planned_group_step(
    group: ParamGroup,
    plan: PlannedGroupStep,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    *,
    replayed: bool = False,
) -> GroupStepRecord:
    apply_clip_coefficient(group.grads, plan.coefficient)
    post_norm = stable_group_norm(group.grads, chunk_elements)
    update_norm = plan.learning_rate * post_norm
    chunked_sgd_update(group.params, group.grads, plan.learning_rate, chunk_elements)
    parameter_after = stable_group_norm(group.params, chunk_elements)

    return GroupStepRecord(
        step=plan.step,
        group_id=plan.group_id,
        parameter_count=group.parameter_count,
        tensor_count=group.ordered_tensor_count(),
        pre_gradient_norm=plan.pre_gradient_norm,
        post_gradient_norm=post_norm,
        clip_coefficient=plan.coefficient,
        clipped=plan.coefficient < 1.0,
        parameter_norm_before=plan.parameter_norm_before,
        update_norm=update_norm,
        parameter_norm_after=parameter_after,
        operation_id=plan.operation_id,
        replayed=replayed,
    )


def process_group(
    group: ParamGroup,
    step: int,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> GroupStepRecord:
    """Clip one complete group and apply its SGD update.

    The group norm is computed from every tensor in that group and from no
    tensor belonging to another group.
    """

    plan = plan_group_step(group, step, chunk_elements)
    return apply_planned_group_step(group, plan, chunk_elements)


def clip_group(
    group: ParamGroup,
    step: int,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> GroupStepRecord:
    """Clip one group's gradients without applying a parameter update.

    This is the integration point for an external optimizer.  The returned
    record describes the gradient norms and scale; parameter norms are
    unchanged by this function.
    """

    plan = plan_group_step(group, step, chunk_elements)
    apply_clip_coefficient(group.grads, plan.coefficient)
    post_norm = stable_group_norm(group.grads, chunk_elements)
    return GroupStepRecord(
        step=plan.step,
        group_id=plan.group_id,
        parameter_count=group.parameter_count,
        tensor_count=group.ordered_tensor_count(),
        pre_gradient_norm=plan.pre_gradient_norm,
        post_gradient_norm=post_norm,
        clip_coefficient=plan.coefficient,
        clipped=plan.coefficient < 1.0,
        parameter_norm_before=plan.parameter_norm_before,
        update_norm=0.0,
        parameter_norm_after=plan.parameter_norm_before,
        operation_id=plan.operation_id,
    )


class SerialGroupClipper:
    """Deterministic single-machine reference path, processing groups in order."""

    def __init__(self, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> None:
        self.chunk_elements = chunk_elements

    def step(self, groups: Sequence[ParamGroup], step: int) -> list[GroupStepRecord]:
        return [process_group(group, step, self.chunk_elements) for group in groups]


def max_relative_error(expected: np.ndarray | Sequence[float], actual: np.ndarray | Sequence[float]) -> float:
    expected_array = np.asarray(expected, dtype=np.float64)
    actual_array = np.asarray(actual, dtype=np.float64)
    if expected_array.shape != actual_array.shape:
        raise ValueError(
            f"shape mismatch for error comparison: {expected_array.shape} vs {actual_array.shape}"
        )
    scale = max(float(np.max(np.abs(expected_array))) if expected_array.size else 0.0, 1e-300)
    difference = np.max(np.abs(expected_array - actual_array)) if expected_array.size else 0.0
    return float(difference / scale)
