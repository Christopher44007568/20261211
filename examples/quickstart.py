#!/usr/bin/env python3
"""Quick start for batch_ot."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from batch_ot import allocate_features  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(20261211)
    x = rng.normal(size=(32, 8))
    y = rng.normal(size=(27, 8))
    mask_x = rng.random((32, 8)) > 0.15
    mask_y = rng.random((27, 8)) > 0.15

    result = allocate_features(
        x,
        y,
        mask_x=mask_x,
        mask_y=mask_y,
        block_rows=8,
        k_neighbors=12,
        ids_a=[f"query-{i:02d}" for i in range(32)],
        ids_b=[f"slot-{j:02d}" for j in range(27)],
    )

    print(f"cost={result.cost:.12f}")
    print(f"row total error={np.max(np.abs(result.row_totals - np.full(32, 1 / 32))):.3e}")
    print(f"col total error={np.max(np.abs(result.col_totals - np.full(27, 1 / 27))):.3e}")
    print(f"sparse edges={result.plan.nnz}, column-generation rounds={result.rounds}")
    print("first allocations:")
    for source, target, weight in result.edge_table()[:8]:
        print(f"  query-{int(source):02d} -> slot-{int(target):02d} weight={weight:.6f}")
    print(f"grad_x shape={result.grad_x.shape}, grad_y shape={result.grad_y.shape}")


if __name__ == "__main__":
    main()
