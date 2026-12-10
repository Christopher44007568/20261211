"""Deterministic sample partitioning and multi-execution-unit gradient aggregation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

from .modules import QuantizedConv2d, QuantizedLinear


LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
GradDict = Dict[str, torch.Tensor]


def mse_sum_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(output, target, reduction="sum")


def partition_sample_indices(
    num_samples: int,
    units: Optional[int] = None,
    *,
    sizes: Optional[Sequence[int]] = None,
    strategy: str = "contiguous",
    seed: int = 0,
) -> List[Tuple[int, ...]]:
    """Partition global sample indices.

    ``sizes`` gives an explicit uneven partition and may contain zero entries.
    Otherwise ``units`` balanced contiguous, round-robin, or seeded random
    contiguous partitions are produced.  The final contiguous block receives the
    remainder and can therefore be an odd tail.
    """

    if num_samples < 0:
        raise ValueError("num_samples must be nonnegative")

    if sizes is not None:
        size_list = [int(size) for size in sizes]
        if any(size < 0 for size in size_list):
            raise ValueError("shard sizes must be nonnegative")
        if sum(size_list) != num_samples:
            raise ValueError(
                f"shard sizes sum to {sum(size_list)}, expected {num_samples}"
            )
        partitions: List[Tuple[int, ...]] = []
        start = 0
        for size in size_list:
            partitions.append(tuple(range(start, start + size)))
            start += size
        return partitions

    if units is None:
        units = 1
    units = int(units)
    if units < 1:
        raise ValueError("units must be at least 1")

    if strategy == "contiguous":
        base, remainder = divmod(num_samples, units)
        sizes = [base + (1 if unit < remainder else 0) for unit in range(units)]
        return partition_sample_indices(num_samples, sizes=sizes)

    if strategy == "round_robin":
        return [tuple(range(unit, num_samples, units)) for unit in range(units)]

    if strategy == "random_contiguous":
        generator = torch.Generator().manual_seed(int(seed))
        permutation = torch.randperm(num_samples, generator=generator).tolist()
        base, remainder = divmod(num_samples, units)
        sizes = [base + (1 if unit < remainder else 0) for unit in range(units)]
        partitions = partition_sample_indices(num_samples, sizes=sizes)
        result: List[Tuple[int, ...]] = []
        offset = 0
        for size in sizes:
            result.append(tuple(permutation[offset : offset + size]))
            offset += size
        return result

    raise ValueError("strategy must be contiguous, round_robin, or random_contiguous")


def partition_from_assignment(
    assignment: Sequence[int], units: Optional[int] = None
) -> List[Tuple[int, ...]]:
    """Build shards from an arbitrary sample-to-unit assignment."""

    assignment_list = [int(value) for value in assignment]
    if units is None:
        units = max(assignment_list, default=-1) + 1
    units = int(units)
    if units < 1 or any(unit < 0 or unit >= units for unit in assignment_list):
        raise ValueError("assignment contains an invalid execution-unit id")
    return [
        tuple(index for index, unit in enumerate(assignment_list) if unit == target)
        for target in range(units)
    ]


def aggregate_grad_dicts(
    local_gradients: Sequence[GradDict],
    *,
    accumulation_dtype: torch.dtype = torch.float64,
) -> GradDict:
    """Sum per-unit gradients in canonical unit order.

    Floating parameters are accumulated in float64 by default so that different
    sample partitions do not accumulate ordering noise at the 1e-6 contract.
    The returned tensors keep each parameter's original dtype.
    """

    if not local_gradients:
        raise ValueError("at least one local gradient dictionary is required")

    names = list(local_gradients[0].keys())
    if any(set(grads.keys()) != set(names) for grads in local_gradients):
        raise ValueError("local gradient dictionaries must contain the same parameter names")

    aggregated: GradDict = {}
    for name in names:
        reference = local_gradients[0][name]
        if reference is None:
            aggregated[name] = None  # type: ignore[assignment]
            continue

        if reference.is_floating_point() and accumulation_dtype != reference.dtype:
            accumulator = reference.detach().to(accumulation_dtype).clone()
            for gradients in local_gradients[1:]:
                accumulator += gradients[name].detach().to(accumulation_dtype)
            aggregated[name] = accumulator.to(reference.dtype)
        else:
            accumulator = reference.detach().clone()
            for gradients in local_gradients[1:]:
                accumulator.add_(gradients[name].detach())
            aggregated[name] = accumulator
    return aggregated


@dataclass
class UnitGradientResult:
    unit_id: int
    indices: Tuple[int, ...]
    loss_sum: float
    gradients: GradDict


class LogicalExecutionUnit:
    """An in-process execution unit with its own model replica."""

    def __init__(self, unit_id: int, model: torch.nn.Module) -> None:
        self.unit_id = int(unit_id)
        self.model = copy.deepcopy(model)

    def compute_sum_gradients(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        indices: Sequence[int],
        loss_fn: LossFn = mse_sum_loss,
    ) -> UnitGradientResult:
        self.model.zero_grad(set_to_none=True)
        index_tensor = torch.as_tensor(list(indices), dtype=torch.long)
        if index_tensor.numel() == 0:
            gradients = {
                name: torch.zeros_like(parameter)
                for name, parameter in self.model.named_parameters()
            }
            return UnitGradientResult(self.unit_id, tuple(indices), 0.0, gradients)

        local_x = x.index_select(0, index_tensor)
        local_y = y.index_select(0, index_tensor)
        output = self.model(local_x)
        loss = loss_fn(output, local_y)
        loss.backward()

        gradients: GradDict = {}
        for name, parameter in self.model.named_parameters():
            if parameter.grad is None:
                gradients[name] = torch.zeros_like(parameter)
            else:
                gradients[name] = parameter.grad.detach().clone()
        return UnitGradientResult(
            unit_id=self.unit_id,
            indices=tuple(indices),
            loss_sum=float(loss.detach().item()),
            gradients=gradients,
        )

    def compute_per_sample_gradients(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        indices: Sequence[int],
        loss_fn: LossFn = mse_sum_loss,
    ) -> List[Tuple[int, GradDict]]:
        """Compute one independent gradient dictionary per global sample id.

        This canonical path is used for the strict partition-equivalence
        contract.  A coordinator sorts the returned contributions by global
        sample id before aggregation, so assigning a sample to a different unit
        cannot change reduction order.
        """

        sample_gradients: List[Tuple[int, GradDict]] = []
        for raw_index in indices:
            sample_index = int(raw_index)
            self.model.zero_grad(set_to_none=True)
            sample_x = x[sample_index : sample_index + 1]
            sample_y = y[sample_index : sample_index + 1]
            loss = loss_fn(self.model(sample_x), sample_y)
            loss.backward()

            gradients: GradDict = {}
            for name, parameter in self.model.named_parameters():
                if parameter.grad is None:
                    gradients[name] = torch.zeros_like(parameter)
                else:
                    gradients[name] = parameter.grad.detach().clone()
            sample_gradients.append((sample_index, gradients))
        return sample_gradients


def iter_qat_layers(model: torch.nn.Module) -> List[Tuple[str, torch.nn.Module, torch.Tensor]]:
    layers: List[Tuple[str, torch.nn.Module, torch.Tensor]] = []
    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear):
            layers.append((name, module.quantizer, module.weight))
        elif isinstance(module, QuantizedConv2d):
            layers.append((name, module.quantizer, module.conv.weight))

    # Also accept a standalone PerChannelQuantizer applied to a named weight.
    from .modules import PerChannelQuantizer

    for name, module in model.named_modules():
        if isinstance(module, PerChannelQuantizer) and not any(
            quantizer is module for _, quantizer, _ in layers
        ):
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent = model.get_submodule(parent_name) if parent_name else model
            weight = getattr(parent, "weight", None)
            if weight is None and hasattr(parent, "conv"):
                weight = parent.conv.weight
            if weight is not None:
                layers.append((name, module, weight))
    return layers


def quantization_signature(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    signature: Dict[str, torch.Tensor] = {}
    for name, quantizer, weight in iter_qat_layers(model):
        result = quantizer.quantize(weight)
        signature[f"{name}.q"] = result.quantized.detach().cpu()
        signature[f"{name}.dequant"] = result.dequantized.detach().cpu()
        signature[f"{name}.scale"] = result.scale.detach().cpu()
    return signature


def compare_quantization_signatures(
    baseline: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    if set(baseline) != set(candidate):
        raise ValueError("quantization signatures have different keys")
    differences: Dict[str, float] = {}
    for key, baseline_tensor in baseline.items():
        candidate_tensor = candidate[key]
        if baseline_tensor.dtype == torch.int8 or baseline_tensor.dtype in (
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            differences[key] = float((baseline_tensor != candidate_tensor).sum().item())
        else:
            differences[key] = float(
                (baseline_tensor - candidate_tensor).abs().max().item()
            )
    return differences


def run_partition_equivalence(
    template: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    partitions: Sequence[Sequence[int]],
    *,
    loss_fn: LossFn = mse_sum_loss,
    accumulation_dtype: torch.dtype = torch.float64,
    include_quantization: bool = True,
    gradient_mode: str = "batch",
) -> Dict[str, Any]:
    """Compare arbitrary sample partitions with one-machine execution.

    ``gradient_mode="batch"`` uses each shard as one batch and is the ordinary
    data-parallel path.  ``gradient_mode="sample_canonical"`` computes one
    gradient per global sample and aggregates in global sample-id order, which
    makes partition assignment numerically invariant even in float32.
    """

    if gradient_mode not in ("batch", "sample_canonical"):
        raise ValueError("gradient_mode must be 'batch' or 'sample_canonical'")

    baseline_unit = LogicalExecutionUnit(-1, template)
    all_indices = list(range(x.shape[0]))
    if gradient_mode == "batch":
        baseline_result = baseline_unit.compute_sum_gradients(x, y, all_indices, loss_fn)
        baseline_grads = baseline_result.gradients
        baseline_loss_sum: Optional[float] = baseline_result.loss_sum
    else:
        baseline_sample_results = baseline_unit.compute_per_sample_gradients(
            x, y, all_indices, loss_fn
        )
        baseline_grads = aggregate_grad_dicts(
            [gradients for _, gradients in baseline_sample_results],
            accumulation_dtype=accumulation_dtype,
        )
        baseline_loss_sum = None
    baseline_quant = quantization_signature(template) if include_quantization else {}

    topology_reports: List[Dict[str, Any]] = []
    global_max_gradient_diff = 0.0
    global_max_quant_diff = 0.0

    for partition_index, indices in enumerate(partitions):
        units = [
            LogicalExecutionUnit(unit_id, template)
            for unit_id in range(len(indices))
        ]
        loss_sum: Optional[float]
        if gradient_mode == "batch":
            unit_results = [
                unit.compute_sum_gradients(x, y, shard, loss_fn)
                for unit, shard in zip(units, indices)
            ]
            aggregated = aggregate_grad_dicts(
                [result.gradients for result in unit_results],
                accumulation_dtype=accumulation_dtype,
            )
            loss_sum = sum(result.loss_sum for result in unit_results)
        else:
            sample_results: List[Tuple[int, GradDict]] = []
            for unit, shard in zip(units, indices):
                sample_results.extend(
                    unit.compute_per_sample_gradients(x, y, shard, loss_fn)
                )
            ordered_sample_results = sorted(sample_results, key=lambda item: item[0])
            ordered_indices = [sample_index for sample_index, _ in ordered_sample_results]
            if ordered_indices != all_indices:
                raise RuntimeError("sample partition did not cover every global sample exactly once")
            aggregated = aggregate_grad_dicts(
                [gradients for _, gradients in ordered_sample_results],
                accumulation_dtype=accumulation_dtype,
            )
            loss_sum = None

        gradient_differences: Dict[str, float] = {}
        for name, baseline_grad in baseline_grads.items():
            candidate_grad = aggregated[name]
            if baseline_grad is None or candidate_grad is None:
                gradient_differences[name] = 0.0
                continue
            max_diff = float((candidate_grad - baseline_grad).abs().max().item())
            gradient_differences[name] = max_diff
            global_max_gradient_diff = max(global_max_gradient_diff, max_diff)

        quant_differences: Dict[str, float] = {}
        if include_quantization:
            # Parameters are not updated during gradient collection, so every
            # replica's quantization result must equal the template baseline.
            candidate_quant = quantization_signature(units[0].model)
            quant_differences = compare_quantization_signatures(baseline_quant, candidate_quant)
            global_max_quant_diff = max(global_max_quant_diff, max(quant_differences.values()))

        topology_reports.append(
            {
                "partition_index": partition_index,
                "unit_count": len(indices),
                "shard_sizes": [len(shard) for shard in indices],
                "loss_sum": loss_sum,
                "baseline_loss_sum": baseline_loss_sum,
                "gradient_max_abs_diff": gradient_differences,
                "quantization_max_diff": quant_differences,
            }
        )

    return {
        "sample_count": int(x.shape[0]),
        "topology_count": len(partitions),
        "gradient_mode": gradient_mode,
        "global_max_gradient_abs_diff": global_max_gradient_diff,
        "global_max_quantization_diff": global_max_quant_diff,
        "gradient_threshold": 1e-6,
        "passed": global_max_gradient_diff < 1e-6
        and global_max_quant_diff <= 0.0,
        "topologies": topology_reports,
    }


class TorchDistributedGradientAggregator:
    """Minimal torch.distributed SUM adapter for real multi-process execution."""

    def __init__(self, backend: str = "gloo") -> None:
        import torch.distributed as dist

        self.dist = dist
        if not dist.is_available():
            raise RuntimeError("torch.distributed is not available")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)

    @property
    def rank(self) -> int:
        return self.dist.get_rank()

    @property
    def world_size(self) -> int:
        return self.dist.get_world_size()

    def all_reduce_parameter_gradients(self, model: torch.nn.Module) -> None:
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.dist.all_reduce(parameter.grad, op=self.dist.ReduceOp.SUM)

    def barrier(self) -> None:
        self.dist.barrier()
