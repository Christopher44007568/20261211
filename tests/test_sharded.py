import os
import random
import subprocess
import sys
from pathlib import Path

import torch

from sparsification import deterministic_topk
from sparsification.sharded import (
    Candidate,
    local_candidates,
    merge_candidates,
    sharded_topk,
)


def test_local_candidates_expand_boundary_ties():
    # k=2 nominal quota but three items share the boundary score.
    scores = torch.tensor([0.9, 0.5, 0.5, 0.5, 0.1])
    cands = local_candidates(scores, local_k=2, global_offset=10)
    assert [c.index for c in cands] == [10, 11, 12, 13]
    assert torch.allclose(
        torch.tensor([c.score for c in cands]),
        torch.tensor([0.9, 0.5, 0.5, 0.5]),
    )


def test_local_candidates_empty_and_short_shard():
    assert local_candidates(torch.empty(0), 3, 0) == []
    short = torch.tensor([1.0, 2.0])
    cands = local_candidates(short, local_k=10, global_offset=4)
    assert [c.index for c in cands] == [5, 4]


def test_sharded_matches_global_including_empty_worker():
    torch.manual_seed(99)
    global_scores = torch.randint(0, 5, (137,)).float()
    boundaries = [0, 20, 47, 47, 100, 137]  # includes an empty worker shard
    shards = [
        global_scores[boundaries[i] : boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]
    k = 17
    expected_values, expected_idx = deterministic_topk(global_scores, k)
    values, idx = sharded_topk(shards, k)
    assert idx.tolist() == expected_idx.tolist()
    assert torch.allclose(values, expected_values)


def test_worker_arrival_reordering_does_not_change_global_result():
    torch.manual_seed(1234)
    global_scores = torch.randint(0, 6, (181,)).float()
    boundaries = [0, 13, 40, 72, 72, 120, 181]
    offsets = boundaries[:-1]
    shards = [
        global_scores[boundaries[i] : boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]
    k = 23
    expected_values, expected_idx = deterministic_topk(global_scores, k)

    # Candidates carry global offsets, so merge must be invariant to the order
    # in which worker messages arrive. This directly covers worker reordering.
    candidate_lists = [
        local_candidates(shard, k, offset)
        for shard, offset in zip(shards, offsets)
    ]
    for seed in range(25):
        shuffled = candidate_lists[:]
        random.Random(seed).shuffle(shuffled)
        values, idx = merge_candidates(shuffled, k)
        assert idx.tolist() == expected_idx.tolist()
        assert torch.allclose(values, expected_values)


def test_sharded_tie_across_shards_uses_global_index():
    scores = torch.tensor([0.7, 0.7, 0.7, 0.7, 0.7])
    shards = [scores[:2], scores[2:]]
    values, idx = sharded_topk(shards, 3)
    assert idx.tolist() == [0, 1, 2]
    assert torch.allclose(values, torch.full((3,), 0.7))

    # Same items presented with a reversed worker message order.
    cands_a = local_candidates(scores[3:], 3, global_offset=3)
    cands_b = local_candidates(scores[:3], 3, global_offset=0)
    values2, idx2 = merge_candidates([cands_a, cands_b], 3)
    assert idx2.tolist() == [0, 1, 2]
    assert torch.allclose(values2, torch.full((3,), 0.7))


def test_merge_deduplicates_repeated_indices():
    a = [Candidate(index=2, score=0.9), Candidate(index=1, score=0.8)]
    b = [Candidate(index=2, score=0.9), Candidate(index=0, score=0.7)]
    values, idx = merge_candidates([a, b], 3)
    assert idx.tolist() == [2, 1, 0]
    assert torch.allclose(values, torch.tensor([0.9, 0.8, 0.7]))


def test_large_global_indices_keep_exact_integer_identity():
    # Larger than 2**53, where float64 cannot represent every integer.
    big_offset = 2**53 + 17
    scores = torch.tensor([0.2, 0.8, 0.5])
    cands = local_candidates(scores, local_k=2, global_offset=big_offset)
    assert [c.index for c in cands] == [big_offset + 1, big_offset + 2]
    values, idx = merge_candidates([cands], 2)
    assert idx.tolist() == [big_offset + 1, big_offset + 2]
    assert torch.allclose(values, torch.tensor([0.8, 0.5]))


def test_sharded_merge_preserves_score_dtype():
    scores = torch.tensor([0.7, 0.2, 0.9, 0.4], dtype=torch.float64)
    values, idx = sharded_topk([scores[:2], scores[2:]], 2)
    assert values.dtype == torch.float64
    assert idx.tolist() == [2, 0]
    assert torch.allclose(values, torch.tensor([0.9, 0.7], dtype=torch.float64))


def test_merge_rejects_conflicting_duplicate_scores():
    import pytest

    with pytest.raises(ValueError, match="conflicting scores"):
        merge_candidates(
            [[Candidate(index=0, score=0.9)], [Candidate(index=0, score=0.1)]], 1
        )


def test_candidate_exchange_is_bounded():
    shard_sizes = [64, 64, 64]
    shards = [torch.randn(size) for size in shard_sizes]
    k = 16
    offset = 0
    counts = []
    for shard in shards:
        cands = local_candidates(shard, k, offset)
        counts.append(len(cands))
        offset += shard.numel()
    assert all(count <= size for count, size in zip(counts, shard_sizes))

    distinct = [torch.arange(size, dtype=torch.float32) for size in shard_sizes]
    offset = 0
    for shard in distinct:
        assert len(local_candidates(shard, k, offset)) == k
        offset += shard.numel()

    # Worst-case ties expand to the whole shard, never beyond it.
    all_tied = torch.ones(64)
    assert len(local_candidates(all_tied, k, 0)) == all_tied.numel()


def test_gloo_distributed_topk_matches_single_process():
    repo_root = Path(__file__).resolve().parents[1]
    worker = repo_root / "tests" / "_distributed_worker.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--standalone",
        str(worker),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DISTRIBUTED_TOPK_OK" in result.stdout
