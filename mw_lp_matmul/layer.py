"""Deterministic multi-worker low-precision linear layer."""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Sequence

import torch
import torch.nn as nn

from .plan import ShardPlan, contiguous_plan, validate_order
from .precision import LowPrecisionConfig
from .workers import WorkerPool, create_worker_pool


@contextmanager
def torch_threads(num_threads: int):
    """Temporarily set PyTorch intra-op threads for one sharded phase."""
    previous = torch.get_num_threads()
    requested = max(1, int(num_threads))
    if requested != previous:
        torch.set_num_threads(requested)
    try:
        yield
    finally:
        if requested != previous:
            torch.set_num_threads(previous)


class ShardedLowPrecisionLinearFunction(torch.autograd.Function):
    """Custom autograd op with row-sharded forward and gradient kernels."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        pool: WorkerPool,
        config: LowPrecisionConfig,
        shard_order: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError("sharded linear expects a flattened 2D input")
        if weight.dim() != 2:
            raise ValueError("weight must have shape (out_features, in_features)")
        if x.shape[1] != weight.shape[1]:
            raise ValueError("in_features mismatch between x and weight")

        # This Function implements its own backward.  Detach master tensors so
        # worker-thread GEMM kernels never try to record autograd or reject
        # ``out=`` writes when a converted tensor aliases a Parameter.
        x = x.detach()
        weight = weight.detach()
        if bias is not None:
            bias = bias.detach()

        row_count, in_features = x.shape
        out_features = weight.shape[0]
        plan = contiguous_plan(row_count, pool.worker_count)
        ordered_shards = plan.execution_order(shard_order)
        if shard_order is not None:
            validate_order(shard_order, pool.worker_count)

        ctx.pool = pool
        ctx.config = config
        ctx.row_plan = plan
        ctx.has_bias = bias is not None
        ctx.input_dtype = x.dtype
        ctx.weight_dtype = weight.dtype

        with torch_threads(config.torch_threads), torch.no_grad():
            x_lp = x.to(config.dtype).contiguous()
            weight_lp = weight.to(config.dtype).contiguous()

            output = torch.empty(
                (row_count, out_features),
                dtype=config.output_dtype,
                device=x.device,
            )
            weight_acc = (
                weight_lp.to(config.accumulation_dtype)
                if config.mixed_accumulation
                else weight_lp
            )

            def compute_row_shard(shard):
                if shard.size == 0:
                    return None
                x_shard_lp = x_lp[shard.start:shard.end]
                if config.mixed_accumulation:
                    x_shard_work = x_shard_lp.to(config.accumulation_dtype)
                else:
                    x_shard_work = x_shard_lp

                output_slice = output[shard.start:shard.end]
                if config.mixed_accumulation:
                    shard_output = torch.mm(x_shard_work, weight_acc.t())
                    output_slice.copy_(shard_output)
                else:
                    torch.mm(
                        x_shard_work,
                        weight_acc.t(),
                        out=output_slice,
                    )

            pool.map(compute_row_shard, ordered_shards)

            if bias is not None:
                output.add_(bias.to(output.dtype))

        ctx.save_for_backward(x_lp, weight_lp)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        pool: WorkerPool = ctx.pool
        config: LowPrecisionConfig = ctx.config
        row_plan: ShardPlan = ctx.row_plan
        x_lp, weight_lp = ctx.saved_tensors

        row_count, in_features = x_lp.shape
        out_features = weight_lp.shape[0]

        # Gradients are accumulated in FP32 even when the activation output was
        # stored in a low-precision dtype.  The returned dtypes match the master
        # parameter/input dtypes used by the caller.
        grad_y = grad_output.detach().to(torch.float32)
        x_acc = x_lp.to(torch.float32)
        weight_acc = weight_lp.to(torch.float32)

        with torch_threads(config.torch_threads), torch.no_grad():
            grad_x_acc = torch.empty(
                (row_count, in_features),
                dtype=torch.float32,
                device=grad_output.device,
            )

            def compute_input_grad(shard):
                if shard.size == 0:
                    return None
                grad_slice = grad_x_acc[shard.start:shard.end]
                shard_grad = torch.mm(
                    grad_y[shard.start:shard.end],
                    weight_acc,
                    out=grad_slice,
                )
                return None

            pool.map(compute_input_grad, row_plan.shards)

            grad_weight_acc = torch.empty(
                (out_features, in_features),
                dtype=torch.float32,
                device=grad_output.device,
            )
            output_plan = contiguous_plan(out_features, pool.worker_count)

            def compute_weight_grad(shard):
                if shard.size == 0:
                    return None
                grad_y_columns = grad_y[:, shard.start:shard.end]
                grad_weight_slice = grad_weight_acc[shard.start:shard.end]
                shard_grad_weight = torch.mm(
                    grad_y_columns.t(),
                    x_acc,
                    out=grad_weight_slice,
                )
                return None

            pool.map(compute_weight_grad, output_plan.shards)

            if ctx.has_bias:
                grad_bias = grad_y.sum(dim=0).to(ctx.weight_dtype)
            else:
                grad_bias = None

        grad_x = grad_x_acc.to(ctx.input_dtype)
        grad_weight = grad_weight_acc.to(ctx.weight_dtype)
        return grad_x, grad_weight, grad_bias, None, None, None


class MultiWorkerLowPrecisionLinear(nn.Module):
    """Linear layer whose row dimension is split across deterministic workers.

    The module uses the same parameter layout as ``torch.nn.Linear``.  Forward
    and backward each write disjoint canonical slices, so changing worker
    count or task completion order cannot transpose elements or change the
    global NaN/finite status.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        num_workers: int = 8,
        backend: str = "thread",
        dtype: torch.dtype = torch.float16,
        accumulation_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype | None = None,
        torch_threads: int = 1,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError("in_features must be positive for an nn.Linear-like layer")
        if out_features < 0:
            raise ValueError("out_features must be non-negative")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_workers = int(num_workers)
        self.backend_name = backend
        self.config = LowPrecisionConfig(
            dtype=dtype,
            accumulation_dtype=accumulation_dtype,
            output_dtype=output_dtype if output_dtype is not None else dtype,
            torch_threads=torch_threads,
        )
        self.pool = create_worker_pool(self.num_workers, backend)
        self.worker_count = self.pool.worker_count

        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, dtype=torch.float32)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self,
        x: torch.Tensor,
        shard_order: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected last dimension {self.in_features}, got {x.shape[-1]}"
            )

        leading_shape = tuple(x.shape[:-1])
        flat_x = x.reshape(-1, self.in_features)
        if not flat_x.is_contiguous():
            flat_x = flat_x.contiguous()

        output = ShardedLowPrecisionLinearFunction.apply(
            flat_x,
            self.weight,
            self.bias,
            self.pool,
            self.config,
            shard_order,
        )
        return output.reshape(*leading_shape, self.out_features)

    def close(self) -> None:
        self.pool.close()

    def __enter__(self) -> "MultiWorkerLowPrecisionLinear":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"workers={self.worker_count}, backend={self.backend_name}, "
            f"dtype={self.config.dtype}, output_dtype={self.config.output_dtype}"
        )


class FP16SingleWorkerLinear(nn.Module):
    """Fair single-worker FP16 control used by the performance gate."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                dtype=torch.float16,
                device=device,
            )
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(self.out_features, dtype=torch.float16, device=device)
            )
            bound = 1.0 / math.sqrt(self.in_features)
            with torch.no_grad():
                self.bias.uniform_(-bound, bound)
        else:
            self.register_parameter("bias", None)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        return torch.nn.functional.linear(x, self.weight, self.bias)


def sharded_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    num_workers: int = 8,
    backend: str = "thread",
    config: LowPrecisionConfig | None = None,
    pool: WorkerPool | None = None,
    shard_order: Sequence[int] | None = None,
) -> torch.Tensor:
    """Functional form of :class:`MultiWorkerLowPrecisionLinear`."""
    own_pool = pool is None
    active_pool = pool or create_worker_pool(num_workers, backend)
    active_config = config or LowPrecisionConfig()
    try:
        return ShardedLowPrecisionLinearFunction.apply(
            x,
            weight,
            bias,
            active_pool,
            active_config,
            shard_order,
        )
    finally:
        if own_pool:
            active_pool.close()
