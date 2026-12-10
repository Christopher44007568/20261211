"""Deterministic sharded batch optimal-transport allocator.

The public entry point is :func:`allocate`.  The solver streams pairwise
cost blocks instead of materializing a complete ``N x M`` cost matrix.  Its
column-generation loop uses sparse transportation LPs and a global block
scan of dual reduced costs as the optimality certificate.
"""

from .api import AllocationResult, allocate, allocate_features, batch_allocate
from .costs import ArrayCostProvider, MaskedFeatureCost
from .reference import full_batch_transport, reference_assignment

__all__ = [
    "AllocationResult",
    "allocate",
    "allocate_features",
    "batch_allocate",
    "ArrayCostProvider",
    "MaskedFeatureCost",
    "full_batch_transport",
    "reference_assignment",
]

__version__ = "1.0.0"
