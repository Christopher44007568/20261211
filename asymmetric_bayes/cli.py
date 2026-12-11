"""Command-line interface for streaming JSONL evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterator

from .decision import AsymmetricBayesianDecision


def load_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration must be a JSON object")
    return config


def read_jsonl_records(handle: Any) -> Iterator[Any]:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc


def build_decision(config: dict[str, Any]) -> AsymmetricBayesianDecision:
    return AsymmetricBayesianDecision(
        config.get("costs", ((0.0, 3.0), (7.0, 0.0))),
        prior=config.get("prior", 0.5),
        prior_odds=config.get("prior_odds"),
        prior_log_odds=config.get("prior_log_odds"),
        actions=config.get("actions", ("decide_h0", "decide_h1")),
        tie_order=config.get("tie_order"),
        deduplicate_evidence_ids=bool(config.get("deduplicate_evidence_ids", True)),
    )


def run_decide(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    decision = build_decision(config)

    if args.input:
        with Path(args.input).open("r", encoding="utf-8") as handle:
            decision.update_many(read_jsonl_records(handle))
    else:
        decision.update_many(read_jsonl_records(sys.stdin))

    report = {
        "tool": "asymmetric-bayes-decision",
        "version": "1.0.0",
        "config": config,
        "result": decision.result().to_dict(),
        "state": decision.state_summary(),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m asymmetric_bayes",
        description="Fixed-state asymmetric-cost Bayesian decision maker.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    decide = subparsers.add_parser(
        "decide", help="stream JSONL evidence and print the decision"
    )
    decide.add_argument("--config", help="JSON config with costs, prior, actions, tie order")
    decide.add_argument("--input", help="JSONL evidence file; defaults to stdin")
    decide.add_argument("--output", help="write the JSON report to this path")
    decide.set_defaults(func=run_decide)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, TypeError, KeyError) as exc:
        print(
            json.dumps(
                {"error": type(exc).__name__, "message": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
