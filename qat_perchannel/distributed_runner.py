"""Real torch.distributed data-parallel demo for the per-channel QAT module.

Launch with:

    PYTHONPATH=$PWD:/home/hj/.local/lib/python3.12/site-packages \
      python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
      -m qat_perchannel.distributed_runner

Each rank receives a contiguous sample shard, computes a sum-loss backward,
and all-reduces parameter gradients.  Rank 0 compares the all-reduced gradients
with a one-process full-batch reference using the same initialization.
"""

from __future__ import annotations

import copy
import json
import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .distributed import partition_sample_indices
from .modules import QuantizedLinear


def main() -> int:
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.manual_seed(20261211)
    num_samples = 16
    in_features = 8
    out_features = 4
    x = torch.randn(num_samples, in_features, dtype=torch.float64)
    y = torch.randn(num_samples, out_features, dtype=torch.float64)

    model = QuantizedLinear(
        in_features,
        out_features,
        backend="blocked",
        channel_block=2,
    ).double()
    reference = copy.deepcopy(model)

    partitions = partition_sample_indices(
        num_samples, units=world_size, strategy="contiguous"
    )
    shard = partitions[rank]
    local_x = x[list(shard)]
    local_y = y[list(shard)]

    model.zero_grad(set_to_none=True)
    local_loss = F.mse_loss(model(local_x), local_y, reduction="sum")
    local_loss.backward()

    for parameter in model.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)

    if rank == 0:
        reference.zero_grad(set_to_none=True)
        reference_loss = F.mse_loss(reference(x), y, reduction="sum")
        reference_loss.backward()

        max_gradient_diff = 0.0
        per_parameter = {}
        for (name, parameter), (_, reference_parameter) in zip(
            model.named_parameters(), reference.named_parameters()
        ):
            difference = float(
                (parameter.grad - reference_parameter.grad).abs().max().item()
            )
            per_parameter[name] = difference
            max_gradient_diff = max(max_gradient_diff, difference)

        report = {
            "world_size": world_size,
            "shard_sizes": [len(shard_indices) for shard_indices in partitions],
            "local_loss_sum": float(local_loss.detach().item()),
            "reference_loss_sum": float(reference_loss.detach().item()),
            "max_gradient_abs_diff": max_gradient_diff,
            "per_parameter_max_abs_diff": per_parameter,
            "threshold": 1e-6,
            "passed": max_gradient_diff < 1e-6,
        }
        print("QAT_DISTRIBUTED_REPORT " + json.dumps(report, ensure_ascii=False))

    dist.barrier()
    dist.destroy_process_group()
    return 0 if rank != 0 or report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
