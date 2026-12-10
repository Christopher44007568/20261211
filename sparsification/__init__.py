"""Activation sparsification components.

The package provides an exact, deterministic top-k selection with an explicit
tie-breaking rule, a sharded (multi-worker) merge that only exchanges bounded
candidate sets, and autograd-aware sparsification primitives whose forward and
backward preserve the original index layout.
"""

from .topk import deterministic_topk, topk_mask, topk_values
from .autograd import (
    TopKMask,
    SparseTopK,
    sparse_apply_tokens,
    sparse_apply_selected_tokens,
    sparse_topk_mask,
    sparse_work_ratio,
)
from .sharded import (
    local_candidates,
    merge_candidates,
    sharded_topk,
    distributed_topk,
)
from .block import GatedTopK, SparseBlock, TokenGate

__all__ = [
    "deterministic_topk",
    "topk_mask",
    "topk_values",
    "TopKMask",
    "sparse_topk_mask",
    "sparse_apply_tokens",
    "sparse_apply_selected_tokens",
    "sparse_work_ratio",
    "SparseTopK",
    "local_candidates",
    "merge_candidates",
    "sharded_topk",
    "distributed_topk",
    "GatedTopK",
    "TokenGate",
    "SparseBlock",
]
