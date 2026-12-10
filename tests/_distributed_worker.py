"""Two-rank gloo check launched with ``python -m torch.distributed.run``."""

import os

import torch
import torch.distributed as dist

from sparsification import deterministic_topk
from sparsification.sharded import distributed_topk


def main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(
        backend="gloo",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    torch.manual_seed(2026)
    full = torch.randint(0, 4, (21,)).double()
    local = full[:11] if rank == 0 else full[11:]
    values, indices = distributed_topk(local, k=6)
    expected_values, expected_idx = deterministic_topk(full, 6)
    assert indices.tolist() == expected_idx.tolist()
    assert values.dtype == torch.float64
    assert torch.allclose(values, expected_values)
    assert indices.numel() == 6
    assert len(set(indices.tolist())) == 6
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("DISTRIBUTED_TOPK_OK")


if __name__ == "__main__":
    main()
