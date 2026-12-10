"""Command-line entry point for decomposition and stream inspection."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .errors import JWTDecompositionError
from .parser import decompose, parse_stream


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _parse_one(token: str, *, strict_empty_signature: bool) -> tuple[bool, dict]:
    try:
        result = decompose(
            token,
            allow_empty_signature=not strict_empty_signature,
        )
    except JWTDecompositionError as exc:
        return False, exc.to_dict()
    return True, result.to_dict()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jwt-decompose",
        description="Decompose JWT/JWS compact strings into exact segments and claims.",
    )
    subparsers = parser.add_subparsers(dest="command")

    parse_parser = subparsers.add_parser("parse", help="Parse one or more token arguments")
    parse_parser.add_argument("tokens", nargs="+", help="Compact JWT/JWS strings")
    parse_parser.add_argument(
        "--strict-empty-signature",
        action="store_true",
        help="Reject an empty signature segment (default: allow alg=none)",
    )

    stream_parser = subparsers.add_parser(
        "stream", help="Read whitespace-delimited tokens from stdin and emit JSON Lines"
    )
    stream_parser.add_argument("--strict-empty-signature", action="store_true")

    benchmark_parser = subparsers.add_parser("benchmark", help="Run throughput benchmark")
    benchmark_parser.add_argument("--count", type=int, default=50_000)
    benchmark_parser.add_argument("--output", default="")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        from .benchmark import main as benchmark_main

        return benchmark_main([f"--count={args.count}", *(["--output", args.output] if args.output else [])])

    if args.command == "stream":
        source = sys.stdin.buffer.read()
        outcomes = parse_stream(
            source,
            allow_empty_signature=not args.strict_empty_signature,
        )
        failed = False
        for outcome in outcomes:
            print(json.dumps(outcome.to_dict(), ensure_ascii=False, default=str))
            failed = failed or not outcome.ok
        return 1 if failed else 0

    if args.command == "parse":
        failed = False
        documents = []
        for token in args.tokens:
            ok, document = _parse_one(
                token, strict_empty_signature=args.strict_empty_signature
            )
            documents.append(document)
            failed = failed or not ok
        if len(documents) == 1:
            _print_json(documents[0])
        else:
            _print_json(documents)
        return 1 if failed else 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
