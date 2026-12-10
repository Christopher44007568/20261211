"""Command-line interface for mining and reference-parity checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .miner import mine
from .model import MiningResult
from .serialization import batch_from_dict, config_from_dict, result_to_dict


def _identity(result: MiningResult) -> tuple[object, ...]:
    return (
        result.selected,
        result.matches,
        result.losses,
        result.classification_losses,
        result.box_losses,
        result.grad_logits,
        result.grad_boxes,
        result.suppressed_indices,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hardbox",
        description="Deterministic post-batch hard box mining",
    )
    parser.add_argument("input", type=Path, help="input batch JSON")
    parser.add_argument(
        "--engine",
        choices=("sweep", "reference"),
        default="sweep",
        help="pair discovery engine (default: sweep)",
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="run both engines and fail unless every identity field matches",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output path (default: stdout)",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indent (default: 2)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        batch = batch_from_dict(payload)
        config = config_from_dict(payload.get("config"))
        result = mine(batch, config, args.engine)
        if args.check_parity:
            reference = mine(batch, config, "reference")
            if _identity(result) != _identity(reference):
                print(
                    "hardbox: reference/sweep identity mismatch",
                    file=sys.stderr,
                )
                return 2
        output = json.dumps(
            result_to_dict(result),
            indent=args.indent,
            sort_keys=True,
        )
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"hardbox: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
