"""Vectorized, distribution-aware region overlap scoring.

Layout conventions
------------------
``pred``   : float tensor of shape ``(C, *spatial)`` with soft scores
             (for example probabilities) for every region. May require grad.
``target`` : integer tensor of shape ``(*spatial,)`` with the region id
             of each pixel, or ``ignore_index`` for pixels that should
             not take part in the evaluation.

For every region ``c`` the score is the soft Dice coefficient

    dice_c = 2 * sum_p(pred[c, p] * [target[p] == c])
                 / (sum_p(pred[c, p]) + sum_p([target[p] == c]))

computed over valid pixels only. A region whose denominator is exactly
zero (no target pixels and all-zero predictions) is defined to score 1.
The aggregate ``score`` is the mean of the per-region scores weighted by
the global target-pixel counts, so regions with zero target pixels carry
exactly zero weight regardless of how nodes are ordered.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

__all__ = ["RegionOverlapResult", "region_overlap_score"]

_MIN_CHUNK = 1 << 14
_MAX_CHUNK = 1 << 22
_MEMORY_FRACTION = 0.17


@dataclass
class RegionOverlapResult:
    """Outputs of :func:`region_overlap_score`.

    ``score``               scalar aggregate score (count-weighted mean).
    ``region_scores``       ``(C,)`` float64 per-region Dice scores.
    ``valid_counts``        ``(C,)`` int64 target-pixel count per region.
    ``total_valid``         scalar int64 number of valid pixels.
    ``local_scores``        ``(C,)`` float64 scores from this node's shard
                            only (before the cross-node reduction).
    ``local_valid_counts``  ``(C,)`` int64 target counts on this shard.
    ``intersection``        ``(C,)`` float64 global soft intersections.
    ``pred_sum``            ``(C,)`` float64 global prediction mass.
    """

    score: torch.Tensor
    region_scores: torch.Tensor
    valid_counts: torch.Tensor
    total_valid: torch.Tensor
    local_scores: torch.Tensor
    local_valid_counts: torch.Tensor
    intersection: torch.Tensor
    pred_sum: torch.Tensor


class _AllReduceSum(torch.autograd.Function):
    """Sum-reduce statistics across nodes."""

    @staticmethod
    def forward(ctx, tensor, group):
        out = tensor.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def _auto_chunk_size(pred, target, num_regions, ignore_index):
    total = target.numel()
    if total == 0:
        return 1
    input_bytes = (
        pred.numel() * pred.element_size()
        + target.numel() * target.element_size()
    )
    bytes_per_pixel = 12
    if ignore_index is not None:
        bytes_per_pixel += 4 * max(num_regions, 1) + 4
    direct_bytes = total * bytes_per_pixel
    if direct_bytes <= input_bytes * _MEMORY_FRACTION:
        return total
    budget = int(input_bytes * _MEMORY_FRACTION)
    chunk = budget // bytes_per_pixel
    return int(max(_MIN_CHUNK, min(_MAX_CHUNK, total, chunk)))


def _local_stats(pred, target, num_regions, ignore_index, chunk_size):
    """Gather all per-region statistics in one sweep over the shard."""
    C = num_regions
    device = pred.device
    f64 = torch.float64
    flat_pred = pred.reshape(C, -1)
    flat_target = target.reshape(-1)

    inter = torch.zeros(C, dtype=f64, device=device)
    psum = torch.zeros(C, dtype=f64, device=device)
    tcount = torch.zeros(C, dtype=f64, device=device)

    total = flat_target.numel()
    if total == 0:
        return inter, psum, tcount
    input_bytes = (
        pred.numel() * pred.element_size()
        + target.numel() * target.element_size()
    )
    psum_step = max(
        1,
        int(input_bytes * _MEMORY_FRACTION // (8 * max(C, 1))),
    )

    valid = None
    if ignore_index is not None:
        valid = flat_target != ignore_index
        if bool(valid.all()):
            valid = None

    if valid is None:
        if bool(flat_target.min() < 0) or bool(
            flat_target.max() >= C
        ):
            raise ValueError(
                "target contains region ids outside [0, num_regions)"
            )
        tcount = torch.bincount(flat_target, minlength=C).to(f64)
        step = max(int(chunk_size), 1)
        for start in range(0, total, step):
            stop = min(start + step, total)
            chunk_target = flat_target[start:stop]
            gathered = flat_pred[:, start:stop].gather(
                0, chunk_target.unsqueeze(0)
            ).squeeze(0)
            inter = inter.index_add(
                0, chunk_target, gathered.to(f64)
            )
        for start in range(0, total, psum_step):
            stop = min(start + psum_step, total)
            psum = psum + flat_pred[:, start:stop].to(f64).sum(
                dim=1
            )
        return inter, psum, tcount

    step = max(int(chunk_size), 1)
    for start in range(0, total, step):
        stop = min(start + step, total)
        chunk_valid = valid[start:stop]
        valid_count = int(chunk_valid.sum())
        if valid_count == 0:
            continue
        chunk_target = flat_target[start:stop]
        valid_target = chunk_target[chunk_valid]
        if bool(valid_target.min() < 0) or bool(
            valid_target.max() >= C
        ):
            raise ValueError(
                "target contains region ids outside [0, num_regions)"
            )
        chunk_pred = flat_pred[:, start:stop]
        if valid_count == chunk_target.numel():
            safe_target = chunk_target
        else:
            safe_target = chunk_target.masked_fill(
                ~chunk_valid, 0
            )
        gathered = chunk_pred.gather(
            0, safe_target.unsqueeze(0)
        ).squeeze(0)
        if valid_count != chunk_target.numel():
            gathered = gathered.masked_fill(~chunk_valid, 0)
        inter = inter.index_add(
            0, safe_target, gathered.to(f64)
        )
        tcount = tcount + torch.bincount(
            valid_target, minlength=C
        ).to(f64)
    valid_psum_step = max(
        1,
        int(
            input_bytes
            * _MEMORY_FRACTION
            // (12 * max(C, 1))
        ),
    )
    for start in range(0, total, valid_psum_step):
        stop = min(start + valid_psum_step, total)
        chunk_valid = valid[start:stop]
        if not bool(chunk_valid.any()):
            continue
        chunk_pred = flat_pred[:, start:stop]
        psum = psum + chunk_pred[:, chunk_valid].to(f64).sum(dim=1)
    return inter, psum, tcount


def _scores_from_stats(inter, psum, tcount):
    denom = psum + tcount
    nonzero = denom > 0
    safe_denom = torch.where(nonzero, denom, torch.ones_like(denom))
    return torch.where(
        nonzero, (2.0 * inter) / safe_denom, torch.ones_like(denom)
    )


def _aggregate(scores, weights):
    total = weights.sum()
    if bool(total > 0):
        return (scores * weights).sum() / total
    return scores.mean()


def region_overlap_score(
    pred,
    target,
    num_regions=None,
    ignore_index=-100,
    chunk_size=None,
    group=None,
):
    """Score spatial-region overlap, jointly across nodes when distributed.

    Every node calls this function on its local shard of ``pred`` and
    ``target``. If ``torch.distributed`` is initialized, the per-region
    statistics are summed across all nodes with a single all-reduce and
    every node receives the same global result; otherwise the local data
    is scored as-is. Gradients of ``score`` and ``region_scores`` flow
    back to the local ``pred`` exactly as in a single-machine run.
    """
    if pred.dim() < 2:
        raise ValueError("pred must have shape (C, *spatial)")
    if not pred.dtype.is_floating_point:
        raise TypeError("pred must be a floating-point tensor")
    if num_regions is None:
        num_regions = pred.shape[0]
    if pred.shape[0] != num_regions:
        raise ValueError("pred region dim does not match num_regions")
    if tuple(target.shape) != tuple(pred.shape[1:]):
        raise ValueError("target shape must equal pred.shape[1:]")
    if chunk_size is None:
        chunk_size = _auto_chunk_size(
            pred, target, num_regions, ignore_index
        )
    elif int(chunk_size) < 1:
        raise ValueError("chunk_size must be a positive integer")

    inter, psum, tcount = _local_stats(
        pred, target, num_regions, ignore_index, chunk_size
    )
    local_scores = _scores_from_stats(inter, psum, tcount)
    local_counts = tcount.to(torch.int64)

    if dist.is_available() and dist.is_initialized():
        packed = _AllReduceSum.apply(
            torch.cat([inter, psum, tcount]), group
        )
        inter, psum, tcount = (
            packed[:num_regions],
            packed[num_regions : 2 * num_regions],
            packed[2 * num_regions :],
        )

    scores = _scores_from_stats(inter, psum, tcount)
    weights = tcount.detach()
    score = _aggregate(scores, weights)
    counts = tcount.to(torch.int64)

    return RegionOverlapResult(
        score=score,
        region_scores=scores,
        valid_counts=counts,
        total_valid=counts.sum(),
        local_scores=local_scores,
        local_valid_counts=local_counts,
        intersection=inter,
        pred_sum=psum,
    )
