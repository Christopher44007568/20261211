#!/usr/bin/env python3
"""Small end-to-end DCGN example with uneven groups and three nodes."""

from __future__ import annotations

import json
import random
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcgn import (  # noqa: E402
    AffineParameters,
    DistributedGroupNorm,
    GroupPlan,
    build_nodes,
    spatial_partition,
    whole_machine_reference,
    compare_batch_result,
)


def main() -> int:
    rng = random.Random(50070)
    sample_count, channels, spatial_count = 4, 7, 24
    length = sample_count * channels * spatial_count
    x = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    dout = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    affine = AffineParameters(
        array("d", [1.0 + 0.05 * rng.random() for _ in range(channels)]),
        array("d", [0.02 * rng.random() for _ in range(channels)]),
    )

    # C=7 and G=3 produce intervals [0,3), [3,5), [5,7); the last group is short.
    plan = GroupPlan.from_num_groups(channels, 3)
    shards = spatial_partition(
        ["edge-node-0", "edge-node-1", "edge-node-2"],
        sample_count,
        spatial_count,
        spatial_sizes=[8, 9, 7],
    )
    nodes = build_nodes(shards, x, plan, spatial_count, dout)
    coordinator = DistributedGroupNorm(plan, affine, kernel="native", parallel=True)
    result = coordinator.run_batch("example-batch", nodes, sample_count, spatial_count)
    reference = whole_machine_reference(
        x, plan, sample_count, spatial_count, affine, dout
    )
    mismatches = compare_batch_result(result, reference, tolerance=1e-10)

    summary = {
        "group_identity_order": list(result.group_identity_order),
        "group_intervals": [group.to_dict() for group in plan.groups],
        "empty_group_ids": list(result.empty_group_ids),
        "node_count": result.coverage_checks["node_count"],
        "family_count": len(result.family_stats),
        "parity_mismatches": mismatches,
        "max_output_relative_error": max(
            abs(a - b) / max(abs(b), 1e-12)
            for a, b in zip(result.output, reference.output, strict=True)
        ),
        "gamma_grad_first_four": list(result.gamma_grad[:4]),
        "beta_grad_first_four": list(result.beta_grad[:4]),
        "kernel": result.coverage_checks["kernel"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
