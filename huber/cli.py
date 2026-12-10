"""Command line entry point for Huber-one."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__, fit_shards
from ._native import HuberError

VALUE_ALIASES = {"x", "value", "values", "y", "measurement", "measure", "location"}
WEIGHT_ALIASES = {"w", "weight", "weights", "sample_weight", "sample_weights"}
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "missing"}


def _normalized(name: str) -> str:
    return "".join(ch for ch in name.strip().lower() if ch.isalnum())


def _pick_column(header: Sequence[str], requested: str | None,
                 aliases: set[str], positional: int) -> int:
    if requested:
        normalized_requested = _normalized(requested)
        for index, name in enumerate(header):
            if _normalized(name) == normalized_requested:
                return index
        raise ValueError(f"column {requested!r} not found")

    normalized_header = [_normalized(name) for name in header]
    for alias in aliases:
        if alias in normalized_header:
            return normalized_header.index(alias)
    return positional if positional < len(header) else -1


def _parse_float(token: str, path: str, line_number: int) -> float:
    text = token.strip()
    if text.lower() in MISSING_TOKENS:
        raise ValueError(f"missing numeric value in {path} line {line_number}")
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(
            f"invalid numeric value {token!r} in {path} line {line_number}"
        ) from exc


def read_csv_shard(path: str,
                  value_column: str | None = None,
                  weight_column: str | None = None) -> tuple[list[float], list[float] | None]:
    source = sys.stdin if path == "-" else Path(path).open("r", encoding="utf-8", newline="")
    try:
        suffix = "tsv" if path != "-" and Path(path).suffix.lower() == ".tsv" else "csv"
        reader = csv.reader(source, delimiter="\t" if suffix == "tsv" else ",")
        rows = [row for row in reader if row and any(cell.strip() for cell in row)]
    finally:
        if path != "-":
            source.close()

    if not rows:
        return [], None

    first = rows[0]
    looks_like_header = any(_normalized(cell) in VALUE_ALIASES or
                           _normalized(cell) in WEIGHT_ALIASES for cell in first)
    if looks_like_header:
        header = first
        data_rows = rows[1:]
        value_index = _pick_column(header, value_column, VALUE_ALIASES, 0)
        weight_index = _pick_column(header, weight_column, WEIGHT_ALIASES, 1)
    else:
        data_rows = rows
        value_index = 0
        weight_index = 1 if len(first) >= 2 and weight_column is None else -1
        if value_column:
            value_index = int(value_column)
        if weight_column:
            weight_index = int(weight_column)

    if value_index < 0:
        raise ValueError(f"cannot identify value column in {path}")

    values: list[float] = []
    weights: list[float] = []
    has_weights = weight_index >= 0
    for line_offset, row in enumerate(data_rows, start=2 if looks_like_header else 1):
        if value_index >= len(row):
            raise ValueError(f"missing value column in {path} line {line_offset}")
        values.append(_parse_float(row[value_index], path, line_offset))
        if has_weights:
            if weight_index >= len(row):
                raise ValueError(f"missing weight column in {path} line {line_offset}")
            weights.append(_parse_float(row[weight_index], path, line_offset))

    return values, weights if has_weights else None


def read_json_shard(path: str) -> tuple[list[float], list[float] | None]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        for key in ("rows", "data", "records", "shards", "items"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError(f"JSON shard {path} must contain a record array")

    values: list[float] = []
    weights: list[float] = []
    has_weights = False
    for index, record in enumerate(payload, 1):
        if isinstance(record, (list, tuple)):
            if not record:
                raise ValueError(f"empty JSON record in {path} index {index}")
            values.append(float(record[0]))
            if len(record) > 1:
                has_weights = True
                weights.append(float(record[1]))
        elif isinstance(record, dict):
            value = None
            weight = None
            for key, item in record.items():
                normalized = _normalized(key)
                if normalized in VALUE_ALIASES and value is None:
                    value = item
                if normalized in WEIGHT_ALIASES and weight is None:
                    weight = item
            if value is None:
                raise ValueError(f"no value field in JSON record {path} index {index}")
            values.append(float(value))
            if weight is not None:
                has_weights = True
                weights.append(float(weight))
        else:
            values.append(float(record))
    return values, weights if has_weights else None


def read_jsonl_shard(path: str) -> tuple[list[float], list[float] | None]:
    values: list[float] = []
    weights: list[float] = []
    has_weights = False
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            record = json.loads(line)
            if isinstance(record, (list, tuple)):
                if not record:
                    raise ValueError(f"empty JSONL record in {path} line {line_number}")
                values.append(float(record[0]))
                if len(record) > 1:
                    has_weights = True
                    weights.append(float(record[1]))
            elif isinstance(record, dict):
                value = None
                weight = None
                for key, item in record.items():
                    normalized = _normalized(key)
                    if normalized in VALUE_ALIASES and value is None:
                        value = item
                    if normalized in WEIGHT_ALIASES and weight is None:
                        weight = item
                if value is None:
                    raise ValueError(
                        f"no value field in JSONL record {path} line {line_number}"
                    )
                values.append(float(value))
                if weight is not None:
                    has_weights = True
                    weights.append(float(weight))
            else:
                values.append(float(record))
    return values, weights if has_weights else None


def read_shard(path: str, value_column: str | None = None,
               weight_column: str | None = None) -> tuple[list[float], list[float] | None]:
    suffix = Path(path).suffix.lower() if path != "-" else ".csv"
    if suffix == ".json":
        return read_json_shard(path)
    if suffix in {".jsonl", ".ndjson"}:
        return read_jsonl_shard(path)
    return read_csv_shard(path, value_column, weight_column)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m huber",
        description="Fit a weighted one-dimensional Huber location estimator.",
    )
    parser.add_argument("--version", action="version", version=f"huber-one {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit = subparsers.add_parser("fit", help="Fit one or more shard files")
    fit.add_argument("paths", nargs="+", help="CSV/TSV/JSON shard paths")
    fit.add_argument("--value-column", help="Value column name or zero-based position")
    fit.add_argument("--weight-column", help="Weight column name or zero-based position")
    fit.add_argument("--tuning", type=float, default=1.345)
    fit.add_argument("--confidence", type=float, default=0.95)
    fit.add_argument("--tolerance", type=float, default=1e-14)
    fit.add_argument("--max-iterations", type=int, default=200)
    fit.add_argument("--quantile-rule", choices=("boundary", "lower"), default="boundary")
    fit.add_argument("--format", choices=("json", "text"), default="json")
    fit.add_argument("--output", help="Write JSON result to this path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "fit":
        parser.error(f"unknown command {args.command!r}")

    try:
        shards = [
            read_shard(path, args.value_column, args.weight_column)
            for path in args.paths
        ]
        result = fit_shards(
            shards,
            tuning=args.tuning,
            confidence=args.confidence,
            tolerance=args.tolerance,
            max_iterations=args.max_iterations,
            quantile_rule=args.quantile_rule,
        )
    except (OSError, ValueError, HuberError) as exc:
        print(f"huber: error: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")

    if args.format == "json":
        print(payload)
    else:
        print(f"location={result.location:.17g}")
        print(f"scale={result.scale:.17g}")
        print(f"objective_mean={result.objective_mean:.17g}")
        print(f"interval95=[{result.interval_low:.17g}, {result.interval_high:.17g}]")
        print(f"iterations={result.iterations} converged={result.converged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
