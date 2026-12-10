"""Command-line interface for chunk F1 evaluation and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from .aggregator import ChunkF1Aggregator
from .benchmark import run_throughput_benchmark
from .reference import evaluate_chunks


def _read_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl_file(path: Path) -> list[Any]:
    records: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return records


def _read_conll_file(path: Path) -> list[dict[str, Any]]:
    """Parse CoNLL-like lines with ``token gold pred`` columns."""

    sequences: list[dict[str, Any]] = []
    gold: list[str] = []
    pred: list[str] = []
    sequence_index = 0

    def flush() -> None:
        nonlocal gold, pred, sequence_index
        if gold:
            sequences.append(
                {
                    "sequence_id": f"conll-{sequence_index}",
                    "start": 0,
                    "gold_labels": gold,
                    "pred_labels": pred,
                }
            )
            sequence_index += 1
        gold = []
        pred = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line.strip() or line.startswith("-DOCSTART-"):
                flush()
                continue
            columns = line.split("\t") if "\t" in line else line.split()
            if len(columns) < 3:
                raise ValueError(f"{path}: unsupported CoNLL line with fewer than 3 columns: {line!r}")
            gold.append(columns[1])
            pred.append(columns[2])
    flush()
    return sequences


def load_records(path: str | Path) -> list[Any]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return _read_jsonl_file(file_path)
    if suffix in {".conll", ".txt", ".tsv"}:
        return _read_conll_file(file_path)
    data = _read_json_file(file_path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("chunks", "records", "sequences", "samples"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        return [data]
    raise ValueError(f"unsupported JSON payload in {file_path}")


def _write_json(path: str | None, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if path:
        Path(path).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def command_eval(args: argparse.Namespace) -> int:
    records = load_records(args.input)
    aggregator = ChunkF1Aggregator(
        scheme=args.scheme,
        zero_division=args.zero_division,
        record_audit=args.audit,
    )
    for record in records:
        aggregator.add_chunk(record)
    streamed = aggregator.finish()
    reference = evaluate_chunks(records, scheme=args.scheme, zero_division=args.zero_division)

    payload: dict[str, Any] = {
        "input": str(args.input),
        "record_count": len(records),
        "scheme": args.scheme,
        "streaming": streamed.to_dict(),
        "full_sequence_reference": reference.to_dict(),
        "counts_match": (
            streamed.gold_entities == reference.gold_entities
            and streamed.predicted_entities == reference.predicted_entities
            and streamed.true_positives == reference.true_positives
        ),
    }
    if args.audit:
        _, audits = evaluate_chunks(
            records,
            scheme=args.scheme,
            zero_division=args.zero_division,
            audit=True,
        )
        payload["audit"] = [audit.to_dict() for audit in audits]

    _write_json(args.output, payload)
    if args.check_parity and not payload["counts_match"]:
        print("chunk aggregator/reference parity check failed", file=sys.stderr)
        return 2
    return 0


def command_bench(args: argparse.Namespace) -> int:
    report = run_throughput_benchmark(
        tokens=args.tokens,
        chunk_size=args.chunk_size,
        repeats=args.repeats,
        min_rate=args.gate,
    )
    _write_json(args.output, report)
    print(
        f"median {report['median_tokens_per_second']:,.0f} tokens/s "
        f"({args.tokens:,} tokens, chunk={args.chunk_size}, {args.repeats} repeats)",
        file=sys.stderr,
    )
    if args.strict and not report["gate_passed"]:
        print(
            f"throughput gate failed: median {report['median_tokens_per_second']:.0f} < {args.gate:.0f}",
            file=sys.stderr,
        )
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chunk_f1",
        description="Exact chunk-boundary entity F1 aggregation",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="Evaluate JSON/JSONL/CoNLL chunk records")
    eval_parser.add_argument("input", help="JSON, JSONL/NDJSON, or CoNLL-like TXT/TSV file")
    eval_parser.add_argument("--output", help="write JSON report to this file")
    eval_parser.add_argument("--scheme", choices=["auto", "bio", "bioes", "raw"], default="auto")
    eval_parser.add_argument("--zero-division", type=float, default=0.0)
    eval_parser.add_argument("--audit", action="store_true", help="include itemized entity audit")
    eval_parser.add_argument("--check-parity", action="store_true", help="fail if streaming and reference differ")
    eval_parser.set_defaults(handler=command_eval)

    bench_parser = subparsers.add_parser("bench", help="run the million-token throughput benchmark")
    bench_parser.add_argument("--tokens", type=int, default=1_000_000)
    bench_parser.add_argument("--chunk-size", type=int, default=1024)
    bench_parser.add_argument("--repeats", type=int, default=5)
    bench_parser.add_argument("--gate", type=float, default=1_000_000.0)
    bench_parser.add_argument("--output", help="write JSON report to this file")
    bench_parser.add_argument("--strict", action="store_true", help="exit nonzero below the gate")
    bench_parser.set_defaults(handler=command_bench)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
