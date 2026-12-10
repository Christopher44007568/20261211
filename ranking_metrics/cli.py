"""Command-line entry point for shard-based ranking evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .aggregator import RankingAggregator
from .core import RankingConfig, RankingMetricError
from .io import load_shard_events, load_stdin_events, write_json_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ranking-metrics",
        description="Aggregate exact full-list NDCG and HitRate from ranking shards.",
    )
    parser.add_argument(
        "shards",
        nargs="*",
        type=Path,
        help="JSONL/JSON/CSV/TSV shard files. Omit to read JSONL from stdin.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Optional cutoff. Default evaluates the complete ranking.",
    )
    parser.add_argument(
        "--gain",
        choices=("exponential", "linear"),
        default="exponential",
        help="NDCG gain function. Exponential uses 2^relevance - 1.",
    )
    parser.add_argument(
        "--empty-user-policy",
        choices=("include_zero", "exclude"),
        default="include_zero",
        help="Whether explicitly empty users contribute zero to the macro mean.",
    )
    parser.add_argument(
        "--duplicate-conflict",
        choices=("ignore", "error", "canonical"),
        default="ignore",
        help="How to handle same candidate ID with inconsistent payloads.",
    )
    parser.add_argument("--output", type=Path, help="Write JSON report to this path.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation.")
    parser.add_argument(
        "--include-ranking",
        action="store_true",
        help="Include canonical ranked identities, scores, relevance and gains.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = RankingConfig(
            k=args.k,
            gain_policy=args.gain,
            empty_user_policy=args.empty_user_policy,
            duplicate_conflict=args.duplicate_conflict,
        )
        aggregator = RankingAggregator(config)

        if args.shards:
            for shard in args.shards:
                for event_type, payload in load_shard_events(shard):
                    if event_type == "record":
                        aggregator.add_record(payload)
                    else:
                        aggregator.declare_user(payload)
        elif not sys.stdin.isatty():
            for event_type, payload in load_stdin_events():
                if event_type == "record":
                    aggregator.add_record(payload)
                else:
                    aggregator.declare_user(payload)
        else:
            parser.print_help(sys.stderr)
            return 2

        report = aggregator.finalize(include_ranking=args.include_ranking).to_dict()
        text = json.dumps(
            report,
            ensure_ascii=False,
            indent=args.indent,
            default=str,
        )
        if args.output:
            write_json_report(args.output, report)
            print(f"wrote {args.output}", file=sys.stderr)
        else:
            print(text)
        return 0
    except (RankingMetricError, ValueError, OSError) as exc:
        print(f"ranking-metrics: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
