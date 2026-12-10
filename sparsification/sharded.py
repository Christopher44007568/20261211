"""Sharded deterministic top-k with bounded candidate exchange.

Workflow
--------
1. Each worker keeps local candidates using the same total ordering as the
   single-process rule (score descending, global index ascending). The local
   boundary is expanded with every item tied on score with the k-th local
   item, so no globally relevant item is dropped before communication. This
   tie expansion is the only stability cost and stays bounded by the local
   shard size.
2. Workers exchange only these candidate pairs ``(global_index, score)``.
   Every worker keeps at most its own shard size candidates, so communication
   is bounded independently of the full global tensor size.
3. The global merge applies the deterministic total order to the concatenated
   candidates. Candidate arrival order (rank order or any worker reordering)
   cannot change the result because ties are resolved by globally unique
   index, not by list position.

The merge deduplicates by global index, so duplicates produced by overlap or
retransmission never create repeated output indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from .topk import deterministic_topk


@dataclass(frozen=True)
class Candidate:
    """A locally retained item addressed by its global flat index."""

    index: int
    score: float


def local_candidates(
    local_scores: torch.Tensor, local_k: int, global_offset: int
) -> List[Candidate]:
    """Retain local candidates including score-ties at the local boundary.

    Args:
        local_scores: 1-D scores owned by one worker.
        local_k: nominal local candidate quota. A short worker with fewer
            elements simply returns all of them.
        global_offset: flat index of ``local_scores[0]`` in the global tensor.

    Returns:
        Candidates sorted by the deterministic total order using global
        indices. The result contains at least ``min(local_k, n)`` items and
        additionally every item tied with the last retained score.
    """
    if local_scores.ndim != 1:
        raise ValueError(
            f"local_scores must be 1-D, got shape {tuple(local_scores.shape)}"
        )
    n = local_scores.numel()
    if local_k < 0:
        raise ValueError(f"local_k must be non-negative, got {local_k}")
    if n == 0 or local_k == 0:
        return []

    values, local_idx = deterministic_topk(local_scores, min(local_k, n))
    boundary_score = values[-1]

    keep_local = torch.zeros(n, dtype=torch.bool, device=local_scores.device)
    keep_local[local_idx] = True
    tied = (local_scores == boundary_score).nonzero(as_tuple=False).flatten()
    extra = tied[~keep_local[tied]]

    selected_local = torch.cat([local_idx, extra])
    global_indices = selected_local + global_offset
    selected_scores = local_scores[selected_local]

    pairs = sorted(
        zip(global_indices.tolist(), selected_scores.tolist()),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return [
        Candidate(index=int(idx), score=float(score)) for idx, score in pairs
    ]


def merge_candidates(
    candidate_shards: Sequence[Sequence[Candidate]],
    k: int,
    score_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge per-worker candidates into the exact global top-k.

    Args:
        candidate_shards: one candidate list per worker. Lists may arrive in
            any order and may contain overlapping indices.
        k: global number of items to keep.

    Returns:
        ``(values, indices)`` of global top-k items, sorted by the
        deterministic total order. Duplicated indices are collapsed before
        selection.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    by_index = {}
    for shard in candidate_shards:
        for cand in shard:
            existing = by_index.get(cand.index)
            if existing is not None and existing != cand.score:
                raise ValueError(
                    f"conflicting scores for global index {cand.index}: "
                    f"{existing} vs {cand.score}"
                )
            by_index[cand.index] = cand.score

    if not by_index or k == 0:
        return (
            torch.empty((0,), dtype=score_dtype),
            torch.empty((0,), dtype=torch.long),
        )

    indices = torch.tensor(sorted(by_index), dtype=torch.long)
    scores = torch.tensor(
        [by_index[int(i)] for i in indices.tolist()], dtype=score_dtype
    )
    values, sel = deterministic_topk(scores, k)
    return values, indices[sel]


def sharded_topk(
    shards: Sequence[torch.Tensor],
    k: int,
    local_k: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-process simulation of the full sharded protocol.

    Args:
        shards: one 1-D score tensor per worker, in logical global
            concatenation order.
        k: global top-k size.
        local_k: per-worker candidate quota, defaulting to ``k``. A larger
            value only exchanges more candidates and never changes the exact
            result.

    Returns:
        ``(values, global_indices)`` identical to a deterministic top-k over
        ``torch.cat(shards)``, regardless of how shard lists are reordered.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    quota = int(k) if local_k is None else int(local_k)
    if quota < 0:
        raise ValueError(f"local_k must be non-negative, got {local_k}")

    offset = 0
    candidate_shards: List[List[Candidate]] = []
    total_size = 0
    for shard in shards:
        if shard.ndim != 1:
            raise ValueError(
                f"each shard must be 1-D, got shape {tuple(shard.shape)}"
            )
        candidate_shards.append(local_candidates(shard, quota, offset))
        offset += shard.numel()
        total_size += shard.numel()

    score_dtype = next(
        (shard.dtype for shard in shards if shard.numel() > 0), torch.float32
    )
    return merge_candidates(
        candidate_shards, min(k, total_size), score_dtype=score_dtype
    )


def distributed_topk(
    local_scores: torch.Tensor,
    k: int,
    local_k: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact global top-k over an initialized ``torch.distributed`` group.

    Called by every rank with that rank's contiguous 1-D shard. Ranks hold
    contiguous global ranges in rank order. The exchanges are bounded: shard
    sizes use one integer per rank, indices use int64 and scores use the
    local score dtype. Full score tensors never leave the rank.

    Returns identical ``(values, global_indices)`` on every rank.
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("torch.distributed is not initialized")
    if local_scores.ndim != 1:
        raise ValueError(
            f"local_scores must be 1-D, got shape {tuple(local_scores.shape)}"
        )

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    size_tensors = [torch.zeros((), dtype=torch.long) for _ in range(world_size)]
    torch.distributed.all_gather(
        size_tensors, torch.tensor(local_scores.numel(), dtype=torch.long)
    )
    shard_sizes = [int(t.item()) for t in size_tensors]
    global_offset = sum(shard_sizes[:rank])
    total_size = sum(shard_sizes)

    quota = int(k) if local_k is None else int(local_k)
    candidates = local_candidates(local_scores, quota, global_offset)
    count = len(candidates)
    index_payload = torch.tensor(
        [c.index for c in candidates], dtype=torch.long
    )
    score_payload = torch.tensor(
        [c.score for c in candidates], dtype=local_scores.dtype
    )

    length_tensors = [torch.zeros((), dtype=torch.long) for _ in range(world_size)]
    torch.distributed.all_gather(
        length_tensors, torch.tensor(count, dtype=torch.long)
    )
    candidate_counts = [int(t.item()) for t in length_tensors]
    max_count = max(candidate_counts, default=0)

    padded_indices = torch.zeros((max_count,), dtype=torch.long)
    padded_scores = torch.zeros((max_count,), dtype=local_scores.dtype)
    padded_indices[:count] = index_payload
    padded_scores[:count] = score_payload
    gathered_indices = [torch.empty_like(padded_indices) for _ in range(world_size)]
    gathered_scores = [torch.empty_like(padded_scores) for _ in range(world_size)]
    torch.distributed.all_gather(gathered_indices, padded_indices)
    torch.distributed.all_gather(gathered_scores, padded_scores)

    candidate_shards = []
    for peer, peer_count in enumerate(candidate_counts):
        peer_indices = gathered_indices[peer][:peer_count]
        peer_scores = gathered_scores[peer][:peer_count]
        candidate_shards.append(
            [
                Candidate(index=int(idx.item()), score=float(score.item()))
                for idx, score in zip(peer_indices, peer_scores)
            ]
        )

    return merge_candidates(
        candidate_shards,
        min(k, total_size),
        score_dtype=local_scores.dtype,
    )
