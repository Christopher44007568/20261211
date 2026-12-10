"""Straightforward per-region loop implementation.

This is the exact baseline: one explicit pass per region with boolean
masks. It shares the score formula with the vectorized implementation
and is used both as the correctness reference and as the speed baseline
that the vectorized path must beat by at least 2x.
"""

from __future__ import annotations

import torch

from .core import RegionOverlapResult, _aggregate

__all__ = ["per_region_reference"]


def per_region_reference(pred, target, num_regions=None, ignore_index=-100):
    if pred.dim() < 2:
        raise ValueError("pred must have shape (C, *spatial)")
    if num_regions is None:
        num_regions = pred.shape[0]
    C = num_regions
    f64 = torch.float64
    flat_pred = pred.reshape(C, -1)
    flat_target = target.reshape(-1)
    valid = flat_target != ignore_index
    valid_target = flat_target[valid]
    valid_pred = flat_pred[:, valid]

    scores = []
    counts = []
    inters = []
    psums = []
    for c in range(C):
        mask = valid_target == c
        count = mask.sum().to(f64)
        inter = valid_pred[c][mask].to(f64).sum()
        psum = valid_pred[c].to(f64).sum()
        denom = psum + count
        if bool(denom > 0):
            scores.append((2.0 * inter) / denom)
        else:
            scores.append(
                torch.ones((), dtype=f64, device=pred.device)
            )
        counts.append(count)
        inters.append(inter)
        psums.append(psum)

    region_scores = torch.stack(scores)
    weights = torch.stack(counts)
    score = _aggregate(region_scores, weights)
    counts_i64 = weights.to(torch.int64)

    return RegionOverlapResult(
        score=score,
        region_scores=region_scores,
        valid_counts=counts_i64,
        total_valid=counts_i64.sum(),
        local_scores=region_scores,
        local_valid_counts=counts_i64,
        intersection=torch.stack(inters),
        pred_sum=torch.stack(psums),
    )
