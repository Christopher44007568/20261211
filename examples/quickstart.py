#!/usr/bin/env python3
"""Minimal runnable example for pair_preference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pair_preference import evaluate_records, evaluate_shards


def main() -> int:
    records = [
        {"vote_id": "vote-001", "left_model": "model-a", "right_model": "model-b", "outcome": "model-a"},
        {"vote_id": "vote-002", "left_model": "model-b", "right_model": "model-a", "outcome": "model-a"},
        {"vote_id": "vote-003", "left_model": "model-a", "right_model": "model-c", "outcome": "tie"},
        {"vote_id": "vote-004", "left_model": "model-c", "right_model": "model-a", "outcome": "model-c"},
        {"vote_id": "vote-001", "left_model": "model-a", "right_model": "model-b", "outcome": "model-a"},
        {"vote_id": "vote-005", "left_model": "model-b", "right_model": "model-c", "outcome": None},
    ]

    report = evaluate_records(records)
    print("status:", report.status)
    print("flags:", ", ".join(report.flags))
    print("diagnostics:", json.dumps(report.diagnostics, ensure_ascii=False, sort_keys=True))
    for pair in report.pairs:
        print(
            f"pair {pair['model_low']} vs {pair['model_high']}: "
            f"wins=({pair['low_wins']},{pair['high_wins']}) ties={pair['ties']} "
            f"low_win_rate={pair['low_win_rate']:.6f} "
            f"CI={pair['low_win_rate_ci']['lower']:.6f}..{pair['low_win_rate_ci']['upper']:.6f}"
        )
    print("ranking:", [(item["rank"], item["model_id"], round(item["tie_adjusted_score"], 6)) for item in report.ranking])

    shards = [records[:3], records[3:]]
    sharded = evaluate_shards(shards)
    print("sharded status:", sharded.status, "pairs:", len(sharded.pairs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
