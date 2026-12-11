#!/usr/bin/env python3
"""Minimal runnable example for multi-state transition statistics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from state_transitions import Shard, TransitionCounter


def main() -> None:
    counter = TransitionCounter(min_row_support=1)

    # A complete ordered sequence.
    counter.add_sequence(["A", "A", "B", "A", "C", "B"])

    # A shard using local renamed labels and a global state map.
    counter.add_shard(
        Shard(
            sequences=[["x", "y", "x"]],
            mapping={"x": "A", "y": "B"},
            shard_id="renamed-shard",
        )
    )

    # Empty shards and missing observations do not create default states/edges.
    counter.add_shard(Shard(shard_id="empty"))
    counter.add_sequence(["A", None, "C"])

    report = counter.report()
    print("states:", report.states)
    print("transition count:", report.transition_count)
    for edge in report.edges:
        print(
            f"{edge.source} -> {edge.target}: "
            f"count={edge.count}, p={edge.probability:.4f}, "
            f"Wilson95=[{edge.confidence_lower:.4f}, {edge.confidence_upper:.4f}]"
        )

    renamed = report.renamed({"A": "活跃", "B": "稳定", "C": "恢复"})
    print("renamed A->B count:", renamed.edge_count_for("活跃", "稳定"))


if __name__ == "__main__":
    main()
