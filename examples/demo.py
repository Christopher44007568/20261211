#!/usr/bin/env python3
"""Small deterministic demonstration of shard-safe ranking aggregation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ranking_metrics import RankingAggregator  # noqa: E402


SHARD_A = [
    {"user_id": "user-1", "candidate_id": "item-a", "score": 0.92, "relevance": 1},
    {"user_id": "user-1", "candidate_id": "item-b", "score": 0.81, "relevance": 0},
    {"user_id": "user-1", "candidate_id": "item-c", "score": 0.81, "relevance": 2},
    {"user_id": "user-2", "candidate_id": "rare-tail", "score": 0.05, "relevance": 1},
]

SHARD_B = [
    # Same candidate identity arrives again through a replayed shard.
    {"user_id": "user-1", "candidate_id": "item-a", "score": 0.92, "relevance": 1},
    {"user_id": "user-1", "candidate_id": "item-d", "score": 0.70, "relevance": None},
    {"user_id": "user-2", "candidate_id": "head", "score": 0.99, "relevance": 0},
]


def main() -> int:
    aggregator = RankingAggregator()
    aggregator.add_many(SHARD_A)
    aggregator.add_shard(SHARD_B)
    aggregator.declare_user("empty-user")

    report = aggregator.finalize(include_ranking=True)
    payload = report.to_dict(include_ranking=True)

    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print(
        "summary:",
        f"users={report.user_count}",
        f"effective={report.effective_user_count}",
        f"unique_candidates={report.unique_candidates}",
        f"duplicates={report.duplicate_observations}",
        f"mean_ndcg={report.mean_ndcg:.12f}",
        f"mean_hit_rate={report.mean_hit_rate:.12f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
