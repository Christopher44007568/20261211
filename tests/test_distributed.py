"""Multi-node correctness: one shared result, exact local gradients."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from region_overlap import per_region_reference, region_overlap_score

C = 7
M = 120001
COEFFS = torch.linspace(0.5, 1.5, C, dtype=torch.float64)


def build_case(seed=0):
    generator = torch.Generator().manual_seed(seed)
    target = torch.randint(0, C, (M,), generator=generator)
    target[target == 0] = 1
    target[target == 5] = 1
    target[target == 6] = 1
    target[7:10] = 5
    target[100:130] = 2
    pred = torch.rand(C, M, generator=generator)
    pred[2] = 0.0
    pred[3] = (target == 3).to(pred.dtype)
    pred[4] = (target == 4).to(pred.dtype) * 0.8 + 0.05
    pred[6] = 0.0
    return pred, target


def shard_indices(world):
    bounds = torch.linspace(0, M, world + 1).long()
    return [
        torch.arange(bounds[rank].item(), bounds[rank + 1].item())
        for rank in range(world)
    ]


def check_against_whole_machine(
    pred_shard,
    target_shard,
    idx,
    pred_full,
    target_full,
):
    out = region_overlap_score(
        pred_shard, target_shard, num_regions=C
    )
    loss = (out.region_scores * COEFFS).sum() + 2.0 * out.score
    loss.backward()

    ref_pred = pred_full.clone().requires_grad_(True)
    ref = per_region_reference(ref_pred, target_full, num_regions=C)
    ref_loss = (ref.region_scores * COEFFS).sum() + 2.0 * ref.score
    ref_loss.backward()

    torch.testing.assert_close(
        out.region_scores, ref.region_scores, rtol=1e-10, atol=1e-12
    )
    torch.testing.assert_close(
        out.score, ref.score, rtol=1e-10, atol=1e-12
    )
    assert torch.equal(out.valid_counts, ref.valid_counts)
    assert torch.equal(out.total_valid, ref.total_valid)
    torch.testing.assert_close(
        pred_shard.grad, ref_pred.grad[:, idx], rtol=1e-5, atol=1e-7
    )
    local_ref = per_region_reference(
        pred_shard.detach(), target_shard, num_regions=C
    )
    torch.testing.assert_close(
        out.local_scores,
        local_ref.region_scores,
        rtol=1e-12,
        atol=1e-12,
    )
    assert torch.equal(
        out.local_valid_counts, local_ref.valid_counts
    )
    return out


def _worker(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        pred_full, target_full = build_case()
        shards = shard_indices(world)

        idx = shards[rank]
        pred_a = pred_full[:, idx].clone().requires_grad_(True)
        out_a = check_against_whole_machine(
            pred_a,
            target_full[idx].clone(),
            idx,
            pred_full,
            target_full,
        )

        permutation = [world - 1 - item for item in range(world)]
        idx_b = shards[permutation[rank]]
        pred_b = pred_full[:, idx_b].clone().requires_grad_(True)
        out_b = check_against_whole_machine(
            pred_b,
            target_full[idx_b].clone(),
            idx_b,
            pred_full,
            target_full,
        )

        torch.testing.assert_close(
            out_a.region_scores,
            out_b.region_scores,
            rtol=1e-10,
            atol=1e-12,
        )
        torch.testing.assert_close(
            out_a.score, out_b.score, rtol=1e-10, atol=1e-12
        )
        assert torch.equal(out_a.valid_counts, out_b.valid_counts)
        for region in (0, 6):
            assert out_a.valid_counts[region].item() == 0
            assert out_b.valid_counts[region].item() == 0
        for tensor in (
            out_a.region_scores,
            out_a.score.reshape(1),
            out_a.valid_counts,
        ):
            gathered = [
                torch.empty_like(tensor) for _ in range(world)
            ]
            dist.all_gather(gathered, tensor)
            for other in gathered:
                torch.testing.assert_close(
                    other, tensor, rtol=0, atol=0
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_distributed_matches_whole_machine(world):
    port = 29511 + world
    mp.spawn(
        _worker, args=(world, port), nprocs=world, join=True
    )
