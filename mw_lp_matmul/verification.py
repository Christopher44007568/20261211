"""End-to-end numerical comparison against a single-machine FP32 linear."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn

from .layer import MultiWorkerLowPrecisionLinear
from .metrics import NUMERICAL_TOLERANCE, ErrorMetrics, compare_tensors
from .precision import LowPrecisionConfig, tensor_status


@dataclass
class LinearCaseResult:
    name: str
    num_workers: int
    shape: tuple[int, ...]
    forward: dict
    input_gradient: dict
    weight_gradient: dict
    bias_gradient: dict | None
    output_status: dict
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compare_linear_case(
    name: str,
    in_features: int,
    out_features: int,
    *,
    batch_shape: Sequence[int] | None = None,
    row_count: int | None = None,
    num_workers: int = 4,
    seed: int = 1234,
    input_scale: float = 0.7,
    upstream_scale: float = 0.3,
    bias: bool = True,
    config: LowPrecisionConfig | None = None,
    shard_order: Sequence[int] | None = None,
    tolerance: float = NUMERICAL_TOLERANCE,
) -> LinearCaseResult:
    """Run one deterministic layer case and compare all three required tensors."""
    if batch_shape is not None and row_count is not None:
        raise ValueError("specify either batch_shape or row_count, not both")
    if batch_shape is None:
        row_count = max(0, int(row_count if row_count is not None else 1))
        input_shape = (row_count, int(in_features))
        comparison_shape = (row_count, int(out_features))
    else:
        input_shape = tuple(int(dim) for dim in batch_shape) + (int(in_features),)
        comparison_shape = tuple(int(dim) for dim in batch_shape) + (int(out_features),)

    torch.manual_seed(seed)
    reference = nn.Linear(in_features, out_features, bias=bias)
    active_config = config or LowPrecisionConfig()
    candidate = MultiWorkerLowPrecisionLinear(
        in_features,
        out_features,
        bias=bias,
        num_workers=num_workers,
        dtype=active_config.dtype,
        accumulation_dtype=active_config.accumulation_dtype,
        output_dtype=active_config.output_dtype,
        torch_threads=active_config.torch_threads,
    )
    candidate.load_state_dict(reference.state_dict())
    reference.eval()
    candidate.eval()

    x = torch.randn(input_shape, dtype=torch.float32) * input_scale
    upstream = torch.randn(comparison_shape, dtype=torch.float32) * upstream_scale

    reference_input = x.clone().requires_grad_(True)
    candidate_input = x.clone().requires_grad_(True)

    reference_output = reference(reference_input)
    candidate_output = candidate(candidate_input, shard_order=shard_order)

    reference_output.backward(upstream)
    candidate_output.float().backward(upstream)

    forward_metrics = compare_tensors(
        candidate_output.float(), reference_output, tolerance=tolerance
    )
    input_grad_metrics = compare_tensors(
        candidate_input.grad, reference_input.grad, tolerance=tolerance
    )
    weight_grad_metrics = compare_tensors(
        candidate.weight.grad, reference.weight.grad, tolerance=tolerance
    )
    if bias:
        bias_grad_metrics: ErrorMetrics | None = compare_tensors(
            candidate.bias.grad, reference.bias.grad, tolerance=tolerance
        )
        bias_dict = bias_grad_metrics.to_dict()
        bias_passed = bias_grad_metrics.passed(tolerance)
    else:
        bias_grad_metrics = None
        bias_dict = None
        bias_passed = True

    output_status = tensor_status(candidate_output)
    passed = (
        forward_metrics.passed(tolerance)
        and input_grad_metrics.passed(tolerance)
        and weight_grad_metrics.passed(tolerance)
        and bias_passed
        and bool(output_status["all_finite"])
    )

    candidate.close()
    return LinearCaseResult(
        name=name,
        num_workers=num_workers,
        shape=input_shape,
        forward=forward_metrics.to_dict(),
        input_gradient=input_grad_metrics.to_dict(),
        weight_gradient=weight_grad_metrics.to_dict(),
        bias_gradient=bias_dict,
        output_status=output_status,
        passed=passed,
    )
