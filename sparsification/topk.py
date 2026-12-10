"""Deterministic exact top-k selection.

Selection rule
--------------
Items are ordered by score in descending order. Ties on the score are broken
by the original flat index in ascending order, i.e. the earliest index wins.
The rule is total, so the result never depends on shard arrival order, worker
rank, thread scheduling or any random tie breaking.

Selection is exact: every selected item has a (score, index) pair that is not
smaller than every dropped item. Approximate selection, duplicated indices and
dropped low-score items that still belong under the rule are therefore
impossible by construction.
"""

from __future__ import annotations

from typing import Tuple

import torch


def _normalize_k(n: int, k: int) -> int:
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    return min(int(k), n)


def deterministic_topk(
    scores: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return exact top-k ``(values, indices)`` on a 1-D score tensor.

    Args:
        scores: 1-D tensor of scores.
        k: number of items to keep, clipped to ``scores.numel()``.

    Returns:
        ``(values, indices)`` where ``indices`` are positions into ``scores``,
        sorted by descending score and ascending index on ties. When ``k == 0``
        or the tensor is empty, both returned tensors are empty.
    """
    if scores.ndim != 1:
        raise ValueError(
            f"deterministic_topk expects a 1-D tensor, got shape {tuple(scores.shape)}"
        )
    n = scores.numel()
    k_eff = _normalize_k(n, k)
    if k_eff == 0:
        empty = scores.new_empty((0,))
        return empty, torch.empty((0,), dtype=torch.long, device=scores.device)

    # torch.sort(stable=True) keeps ascending index order among equal keys, so
    # sorting by -score gives the exact (score desc, index asc) total order.
    order = torch.argsort(-scores, stable=True)
    selected = order[:k_eff]
    return scores[selected], selected


def topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask of the exact deterministic top-k positions.

    The mask has the same shape as ``scores``. A 2-D tensor is handled per row
    (group), which makes the operation usable for per-token activation
    sparsification where each row is an independent activation group.
    """
    if scores.ndim <= 1:
        flat = scores.reshape(-1)
        _, idx = deterministic_topk(flat, k)
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[idx] = True
        return mask.reshape(scores.shape)

    mask = torch.zeros_like(scores, dtype=torch.bool)
    group_size = scores.shape[-1]
    k_eff = _normalize_k(group_size, k)
    if k_eff == 0:
        return mask

    # Vectorized grouped stable sort. Stable sort preserves ascending column
    # order within equal scores, giving the same tie rule as the 1-D path.
    order = torch.argsort(-scores, dim=-1, stable=True)
    selected = order[..., :k_eff]
    mask.scatter_(-1, selected, True)
    return mask


def topk_values(
    scores: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Grouped exact top-k values and indices for a 2-D score tensor.

    Returns ``(values, indices)`` of shape ``(rows, min(k, cols))``. Within a
    row the entries follow descending score and ascending index on ties.
    """
    if scores.ndim == 1:
        return deterministic_topk(scores, k)
    if scores.ndim != 2:
        raise ValueError(
            f"topk_values supports 1-D or 2-D tensors, got shape {tuple(scores.shape)}"
        )
    k_eff = _normalize_k(scores.shape[-1], k)
    if k_eff == 0:
        return (
            scores.new_empty((scores.shape[0], 0)),
            torch.empty(
                (scores.shape[0], 0), dtype=torch.long, device=scores.device
            ),
        )
    order = torch.argsort(-scores, dim=-1, stable=True)[..., :k_eff]
    return torch.gather(scores, -1, order), order
