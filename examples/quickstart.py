#!/usr/bin/env python3
"""Minimal deterministic example for SparseEmbeddingBagLayer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sparse_embedding_bag import BagShard, SparseEmbeddingBagLayer


def main() -> None:
    dim = 4
    layer = SparseEmbeddingBagLayer(
        dim=dim, dtype="d", backend="inline", init_scale=0.1, seed=20261211
    )

    # Two empty bags are represented by repeated equal offsets. -1 and None
    # are both explicit missing features and never enter counts or denominators.
    result = layer.train_batch(
        ids=[3, 3, -1, None, 7, 3],
        offsets=[0, 0, 4, 6],
        grad_output=[
            [0.0, 0.0, 0.0, 0.0],
            [0.2, 0.1, -0.1, 0.0],
            [0.3, -0.2, 0.4, 0.1],
        ],
        lr=0.01,
        mode="mean",
        num_shards=2,
        return_gradients=True,
    )

    print("outputs:", [round(value, 6) for value in result.outputs])
    for feature_id in (3, 7):
        print(
            f"id={feature_id} count={result.count_for_id(feature_id)} "
            f"gradient={[round(value, 6) for value in result.gradient_for_id(feature_id)]} "
            f"parameter={[round(value, 6) for value in result.parameter_for_id(feature_id)]}"
        )

    skew_shards = [
        BagShard(
            ids=[11],
            offsets=[0, 1],
            grad_output=[[0.1, 0.2, 0.3, 0.4]],
            dim=dim,
            bag_indices=[0],
            name="tiny-shard",
        ),
        BagShard(
            ids=[12, 12, 13, -1, 12] * 40,
            offsets=[0, 200],
            grad_output=[[0.05, -0.05, 0.1, -0.1]],
            dim=dim,
            bag_indices=[1],
            name="large-skew-shard",
        ),
        BagShard(
            ids=[],
            offsets=[0, 0],
            grad_output=[[0.0, 0.0, 0.0, 0.0]],
            dim=dim,
            bag_indices=[2],
            name="empty-shard",
        ),
    ]
    shard_result = layer.train_shards(skew_shards, lr=0.01)
    print("skew shard outputs:", [round(value, 6) for value in shard_result.outputs])
    print("memory:", layer.memory_report())


if __name__ == "__main__":
    main()
