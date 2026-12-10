"""Command line interface for inspecting, querying, and benchmarking MMDBs."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import __version__
from .benchmark import hotspot_addresses, run_benchmark
from .errors import MMDBError
from .reader import Reader


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, bytearray):
        return {"bytes_hex": bytes(value).hex()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mmdbreader",
        description="Exact mmap-backed MaxMind DB reader with pointer traces.",
    )
    parser.add_argument("--version", action="version", version=f"mmdbreader {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="show metadata and reader statistics")
    inspect.add_argument("database")
    inspect.add_argument("--json", action="store_true")

    lookup = sub.add_parser("lookup", help="look up one or more IP addresses")
    lookup.add_argument("database")
    lookup.add_argument("addresses", nargs="+")
    lookup.add_argument("--json", action="store_true")
    lookup.add_argument(
        "--trace",
        action="store_true",
        help="include every search-tree record and data-pointer step",
    )
    lookup.add_argument(
        "--fast-path",
        action="store_true",
        help="start IPv4-in-IPv6 traces at the metadata IPv4 subtree",
    )
    lookup.add_argument(
        "--no-cache", action="store_true", help="disable both exact-address and record caches"
    )

    bench = sub.add_parser("bench", help="measure hot-query p99 and cache overhead")
    bench.add_argument("database")
    bench.add_argument(
        "--addresses",
        nargs="*",
        help="hot addresses; defaults to sampled network starts and ends",
    )
    bench.add_argument("--iterations", type=int, default=20_000)
    bench.add_argument("--warmup", type=int, default=200)
    bench.add_argument("--p99-us", type=float, default=50.0)
    bench.add_argument("--aux-ratio", type=float, default=0.20)
    bench.add_argument("--json", action="store_true")
    bench.add_argument(
        "--skip-memory-gate",
        action="store_true",
        help="report but do not fail on tiny databases whose metadata alone exceeds 20%%",
    )
    return parser


def _reader(args: argparse.Namespace) -> Reader:
    if getattr(args, "no_cache", False):
        return Reader(args.database, record_cache=False, address_cache=False)
    return Reader(args.database)


def _emit(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2))
        return
    if isinstance(payload, dict) and "p99_us" in payload:
        print(f"addresses: {len(payload['addresses'])}")
        print(f"iterations: {payload['iterations']}")
        print(f"p50: {payload['p50_us']:.2f} us")
        print(f"p95: {payload['p95_us']:.2f} us")
        print(f"p99: {payload['p99_us']:.2f} us")
        print(f"max: {payload['max_us']:.2f} us")
        print(f"data section: {payload['data_section_size']} bytes")
        print(f"reader auxiliary: {payload['reader_aux_bytes']} bytes")
        print(f"reader auxiliary ratio: {payload['reader_aux_ratio']:.2%}")
        print(f"record cache: {payload['record_cache_bytes']} bytes")
        print(f"latency target: {'PASS' if payload['meets_latency'] else 'FAIL'}")
        print(
            "working-set target: "
            f"{'PASS' if payload['meets_working_set'] else 'FAIL'}"
        )
        return
    print(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect":
            with Reader(args.database) as reader:
                payload = {
                    "metadata": reader.metadata().to_dict(),
                    "stats": reader.stats(),
                }
            _emit(payload, args.json)
            return 0

        if args.command == "lookup":
            with _reader(args) as reader:
                results = []
                for address in args.addresses:
                    if args.trace:
                        results.append(
                            reader.lookup_trace(
                                address, from_root=not args.fast_path
                            ).to_dict()
                        )
                    else:
                        record, prefix = reader.get_with_prefix_len(address)
                        results.append(
                            {
                                "address": address,
                                "record": record,
                                "prefix_len": prefix,
                            }
                        )
            _emit(results[0] if len(results) == 1 else results, args.json)
            return 0

        if args.command == "bench":
            with _reader(args) as reader:
                addresses = args.addresses or hotspot_addresses(reader)
                result = run_benchmark(
                    reader,
                    addresses,
                    iterations=args.iterations,
                    warmup=args.warmup,
                    target_p99_us=args.p99_us,
                    target_working_set_ratio=args.aux_ratio,
                )
            _emit(result, args.json)
            if not result["meets_latency"]:
                return 2
            if not args.skip_memory_gate and not result["meets_working_set"]:
                return 3
            return 0
    except (OSError, ValueError, TypeError, RuntimeError, MMDBError) as exc:
        print(f"mmdbreader: {exc}", file=sys.stderr)
        return 1

    parser.error("unknown command")
    return 2
