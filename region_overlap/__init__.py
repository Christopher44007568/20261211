"""Distributed spatial-region overlap scoring.

Computes per-region overlap (Dice) scores between soft predictions and
hard region targets. When ``torch.distributed`` is initialized, every
node contributes its local shard and all nodes obtain the same single
global result through one all-reduce, with gradients flowing back to
each node's local predictions exactly as a single-machine run would
produce them.
"""

from .core import RegionOverlapResult, region_overlap_score
from .reference import per_region_reference

__all__ = [
    "RegionOverlapResult",
    "region_overlap_score",
    "per_region_reference",
]
