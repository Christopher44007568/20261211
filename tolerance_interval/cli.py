"""Command-line interface and deterministic throughput benchmark."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from .core import ToleranceAccumulator, ToleranceIntervalError


def parse_number(text: str) -> Any:
    token = text.strip()
    if not token:
        raise ValueError("empty numeric token")
    try:
        return int(token)
    except ValueError:
        return float(token)


def _json_records(text: str) -> list[Any]:
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("values", "samples", "data", "x"):
            value = parsed.get(key)
            if isinstance(value, list):
                return value
        if "value" in parsed:
            return [parsed["value"]]
    raise ValueError("JSON input must be a number array or contain a values list")


def _jsonl_record_values(
    record: Any, source_name: str, line_number: int
) -> list[Any]:
    if isinstance(record, bool):
        return [record]
    if isinstance(record, (int, float)):
        return [record]
    if isinstance(record, list):
        return record
    if isinstance(record, dict):
        value: Any | None = None
        for key in ("value", "x", "sample", "data", "y"):
            if key in record:
                value = record[key]
                break
        if value is None:
            raise ValueError(
                f"{source_name}:{line_number}: object has no numeric value field"
            )
        if isinstance(value, list):
            return value
        return [value]
    raise ValueError(
        f"{source_name}:{line_number}: unsupported JSONL record {record!r}"
    )


def _load_jsonl_stream(
    stream: TextIO, source_name: str, accumulator: ToleranceAccumulator
) -> int:
    records_seen = 0
    batch: list[Any] = []
    batch_size = 8192
    for line_number, line in enumerate(stream, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{source_name}:{line_number}: invalid JSONL: {exc.msg}"
            ) from exc
        batch.extend(_jsonl_record_values(record, source_name, line_number))
        if len(batch) >= batch_size:
            records_seen += accumulator.add_many(batch)
            batch.clear()
    if batch:
        records_seen += accumulator.add_many(batch)
    return records_seen


def _csv_header_config(first_row: list[str]) -> tuple[int, bool]:
    header = [cell.strip().lower() for cell in first_row]
    if not header or not any(header):
        return 0, False
    try:
        parse_number(header[0])
    except ValueError:
        for candidate in ("value", "x", "sample", "data"):
            if candidate in header:
                return header.index(candidate), True
        return 0, True
    return 0, False


def _add_csv_row(
    row: list[str],
    row_number: int,
    value_column: int,
    source_name: str,
) -> Any:
    if not row or not any(cell.strip() for cell in row):
        return None
    if value_column >= len(row):
        raise ValueError(
            f"{source_name}:{row_number}: no column {value_column + 1}"
        )
    try:
        value = parse_number(row[value_column])
    except ValueError as exc:
        raise ValueError(f"{source_name}:{row_number}: {exc}") from exc
    return value


def _load_csv_stream(
    stream: TextIO, source_name: str, accumulator: ToleranceAccumulator
) -> int:
    reader = csv.reader(stream)
    try:
        first_row = next(reader)
    except StopIteration:
        return 0

    value_column, has_header = _csv_header_config(first_row)
    records_seen = 0
    batch: list[Any] = []
    batch_size = 8192
    if not has_header:
        value = _add_csv_row(first_row, 1, value_column, source_name)
        if value is not None:
            batch.append(value)

    for row_number, row in enumerate(reader, start=2):
        value = _add_csv_row(
            row, row_number, value_column, source_name
        )
        if value is not None:
            batch.append(value)
        if len(batch) >= batch_size:
            records_seen += accumulator.add_many(batch)
            batch.clear()
    if batch:
        records_seen += accumulator.add_many(batch)
    return records_seen


def detect_format(path: str, declared: str, text: str) -> str:
    if declared != "auto":
        return declared
    lower_path = path.lower()
    if lower_path.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if lower_path.endswith(".csv"):
        return "csv"
    if lower_path.endswith(".json"):
        return "json"
    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        return "json"
    return "jsonl"


def load_into_accumulator(
    path: str,
    fmt: str,
    accumulator: ToleranceAccumulator,
) -> dict[str, int]:
    if path == "-":
        source_name = "<stdin>"
        text = sys.stdin.read()
        actual_format = detect_format(source_name, fmt, text)
        if actual_format == "json":
            values = _json_records(text)
            accumulator.add_many(values)
            return {"records_seen": len(values)}
        if actual_format == "csv":
            return {
                "records_seen": _load_csv_stream(
                    io.StringIO(text), source_name, accumulator
                )
            }
        return {
            "records_seen": _load_jsonl_stream(
                io.StringIO(text), source_name, accumulator
            )
        }

    source_path = Path(path)
    source_name = str(source_path)
    if fmt != "auto":
        actual_format = fmt
        with source_path.open("r", encoding="utf-8", newline="") as stream:
            if actual_format == "jsonl":
                seen = _load_jsonl_stream(stream, source_name, accumulator)
            elif actual_format == "csv":
                seen = _load_csv_stream(stream, source_name, accumulator)
            elif actual_format == "json":
                values = _json_records(stream.read())
                accumulator.add_many(values)
                seen = len(values)
            else:  # pragma: no cover - argparse restricts choices
                raise ToleranceIntervalError(f"unsupported format {actual_format}")
        return {"records_seen": seen}

    lower_name = source_name.lower()
    if lower_name.endswith((".jsonl", ".ndjson")):
        with source_path.open("r", encoding="utf-8") as stream:
            seen = _load_jsonl_stream(stream, source_name, accumulator)
        return {"records_seen": seen}
    if lower_name.endswith(".csv"):
        with source_path.open("r", encoding="utf-8", newline="") as stream:
            seen = _load_csv_stream(stream, source_name, accumulator)
        return {"records_seen": seen}
    if lower_name.endswith(".json"):
        values = _json_records(source_path.read_text(encoding="utf-8"))
        accumulator.add_many(values)
        return {"records_seen": len(values)}

    text = source_path.read_text(encoding="utf-8")
    actual_format = detect_format(source_name, "auto", text)
    if actual_format == "json":
        values = _json_records(text)
        accumulator.add_many(values)
        return {"records_seen": len(values)}
    if actual_format == "csv":
        return {
            "records_seen": _load_csv_stream(
                io.StringIO(text), source_name, accumulator
            )
        }
    return {
        "records_seen": _load_jsonl_stream(
            io.StringIO(text), source_name, accumulator
        )
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tolerance_interval.cli",
        description="Exact distribution-free tolerance intervals from order statistics.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    estimate = subparsers.add_parser("estimate", help="estimate an interval from inputs")
    estimate.add_argument("--input", "-i", action="append", default=[],
                          help="input path; repeat for shards, use - for stdin")
    estimate.add_argument("--format", choices=["auto", "jsonl", "csv", "json"],
                         default="auto")
    estimate.add_argument("--coverage", type=float, default=0.95,
                          help="target coverage in (0, 1], default 0.95")
    estimate.add_argument("--confidence", type=float, default=None,
                          help="optional exact confidence in (0, 1)")
    estimate.add_argument("--rule", choices=["symmetric_offsets", "central_count"],
                          default="symmetric_offsets")
    estimate.add_argument("--side", choices=["two-sided", "lower"],
                          default="two-sided")
    estimate.add_argument("--output", "-o", default=None)
    estimate.add_argument("--compact", action="store_true",
                         help="emit compact JSON instead of indented JSON")

    bench = subparsers.add_parser("bench", help="run the throughput benchmark")
    bench.add_argument("--records", "-n", type=int, default=1_000_000)
    bench.add_argument("--rounds", "-r", type=int, default=3)
    bench.add_argument("--seed", type=int, default=50071)
    bench.add_argument("--cardinality", type=int, default=0,
                       help="distinct integer values; 0 means continuous random floats")
    bench.add_argument("--coverage", type=float, default=0.95)
    bench.add_argument("--output", "-o", default=None)

    return parser


def run_estimate(args: argparse.Namespace) -> int:
    accumulator = ToleranceAccumulator(
        args.coverage,
        confidence=args.confidence,
        rank_rule=args.rule,
        side=args.side,
        on_invalid="ignore",
    )
    if not args.input:
        args.input = ["-"]

    input_info: list[dict[str, Any]] = []
    for path in args.input:
        info = load_into_accumulator(path, args.format, accumulator)
        info["path"] = path
        input_info.append(info)

    result = accumulator.result()
    report = {
        "inputs": input_info,
        "report": result.to_dict(),
    }
    text = json.dumps(
        report,
        ensure_ascii=False,
        allow_nan=True,
        indent=None if args.compact else 2,
    )
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def generate_bench_data(n: int, cardinality: int, seed: int) -> list[Any]:
    rng = random.Random(seed)
    if cardinality > 0:
        return [rng.randrange(cardinality) for _ in range(n)]
    return [rng.random() * 1_000_000.0 for _ in range(n)]


def run_bench(args: argparse.Namespace) -> int:
    if args.records <= 0 or args.rounds <= 0:
        raise ToleranceIntervalError("records and rounds must be positive")
    data = generate_bench_data(
        args.records, args.cardinality, args.seed
    )
    round_reports: list[dict[str, Any]] = []

    for round_index in range(args.rounds):
        accumulator = ToleranceAccumulator(args.coverage)
        start = time.perf_counter()
        accepted = accumulator.add_many(data)
        ingest_seconds = time.perf_counter() - start

        start_finalize = time.perf_counter()
        result = accumulator.result()
        finalize_seconds = time.perf_counter() - start_finalize

        round_reports.append(
            {
                "round": round_index + 1,
                "accepted": accepted,
                "distinct_count": result.distinct_count,
                "ingest_seconds": ingest_seconds,
                "finalize_seconds": finalize_seconds,
                "ingest_rps": accepted / ingest_seconds,
                "end_to_end_rps": args.records
                / (ingest_seconds + finalize_seconds),
                "lower": result.lower,
                "upper": result.upper,
                "lower_rank": result.lower_rank,
                "upper_rank": result.upper_rank,
            }
        )

    ingest_rps = sorted(item["ingest_rps"] for item in round_reports)
    end_to_end_rps = sorted(item["end_to_end_rps"] for item in round_reports)
    report = {
        "records": args.records,
        "rounds": args.rounds,
        "cardinality": args.cardinality or args.records,
        "coverage": args.coverage,
        "gate_ingest_rps": 1_000_000,
        "median_ingest_rps": ingest_rps[len(ingest_rps) // 2],
        "median_end_to_end_rps": end_to_end_rps[len(end_to_end_rps) // 2],
        "passed": ingest_rps[len(ingest_rps) // 2] >= 1_000_000,
        "rounds_detail": round_reports,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "estimate":
            return run_estimate(args)
        if args.command == "bench":
            return run_bench(args)
    except (ToleranceIntervalError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command}")  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
