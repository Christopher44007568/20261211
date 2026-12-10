"""Data structures for disjoint parameter groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class ParamGroup:
    """One independently clipped parameter group.

    Every array in ``params`` and ``grads`` belongs to this group only.  Group
    identity is carried through every norm report and recovery record.
    """

    group_id: str
    params: Sequence[np.ndarray]
    grads: Sequence[np.ndarray]
    max_norm: float = 1.0
    learning_rate: float = 0.01
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("group_id must be a non-empty string")
        if self.max_norm < 0.0 or not np.isfinite(self.max_norm):
            raise ValueError("max_norm must be a finite non-negative number")
        if self.learning_rate < 0.0 or not np.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be a finite non-negative number")
        if len(self.params) != len(self.grads):
            raise ValueError(
                f"group {self.group_id!r} has {len(self.params)} parameters "
                f"but {len(self.grads)} gradients"
            )
        for index, (parameter, gradient) in enumerate(zip(self.params, self.grads)):
            if parameter.shape != gradient.shape:
                raise ValueError(
                    f"group {self.group_id!r} tensor {index} shape mismatch: "
                    f"{parameter.shape} vs {gradient.shape}"
                )
            if not np.issubdtype(parameter.dtype, np.floating) or not np.issubdtype(
                gradient.dtype, np.floating
            ):
                raise TypeError(
                    f"group {self.group_id!r} tensor {index} must use floating arrays"
                )

    @property
    def parameter_count(self) -> int:
        return int(sum(int(array.size) for array in self.params))

    @property
    def gradient_count(self) -> int:
        return int(sum(int(array.size) for array in self.grads))

    def ordered_tensor_count(self) -> int:
        return len(self.params)


@dataclass
class GroupStepRecord:
    """Norm and update evidence for one ``(step, group_id)`` operation."""

    step: int
    group_id: str
    parameter_count: int
    tensor_count: int
    pre_gradient_norm: float
    post_gradient_norm: float
    clip_coefficient: float
    clipped: bool
    parameter_norm_before: float
    update_norm: float
    parameter_norm_after: float
    operation_id: str
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "group_id": self.group_id,
            "parameter_count": self.parameter_count,
            "tensor_count": self.tensor_count,
            "pre_gradient_norm": self.pre_gradient_norm,
            "post_gradient_norm": self.post_gradient_norm,
            "clip_coefficient": self.clip_coefficient,
            "clipped": self.clipped,
            "parameter_norm_before": self.parameter_norm_before,
            "update_norm": self.update_norm,
            "parameter_norm_after": self.parameter_norm_after,
            "operation_id": self.operation_id,
            "replayed": self.replayed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroupStepRecord":
        return cls(**data)
