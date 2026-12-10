"""Tiny standard-library readers for JSONL, JSON and CSV/TSV shards."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterator, TextIO


def iter_jsonl(stream: TextIO) -> Iterator[dict[str, Any]]:
    for line_number, line in enumerate(stream, start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL on line {line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"JSONL line {line_number} must contain an object")
        yield value


def _candidate_events(user_id: Any, candidates: list[Any]) -> Iterator[tuple[str, Any]]:
    if not candidates:
        yield "empty_user", user_id
        return
    for candidate in candidates:
        if isinstance(candidate, dict):
            yield "record", {"user_id": user_id, **candidate}
        elif isinstance(candidate, (list, tuple)) and len(candidate) in (2, 3):
            yield "record", (user_id, *candidate)
        else:
            yield "record", {"user_id": user_id, "candidate": candidate}


def events_from_json_object(obj: Any) -> Iterator[tuple[str, Any]]:
    """Yield ``("record", record)`` and ``("empty_user", user_id)`` events."""
    if isinstance(obj, list):
        for item in obj:
            yield "record", item
        return
    if not isinstance(obj, dict):
        raise ValueError("JSON shard must contain an object or a list of records")

    for list_key in ("records", "candidates", "events", "rows", "data"):
        value = obj.get(list_key)
        if isinstance(value, list):
            for record in value:
                yield "record", record
            return

    users = obj.get("users")
    if isinstance(users, list):
        for user in users:
            if not isinstance(user, dict):
                continue
            user_id = user.get("user_id") or user.get("uid") or user.get("user")
            candidates = user.get("candidates", user.get("ranked_candidates", []))
            if isinstance(candidates, list):
                yield from _candidate_events(user_id, candidates)
        return

    if any(key in obj for key in ("user_id", "userId", "user", "uid")):
        yield "record", obj
        return

    # Mapping form: {"user-1": [candidate, ...], "user-2": {...}}.
    for user_id, value in obj.items():
        if isinstance(value, list):
            yield from _candidate_events(user_id, value)
        elif isinstance(value, dict):
            candidates = value.get("candidates", value.get("ranked_candidates"))
            if isinstance(candidates, list):
                yield from _candidate_events(user_id, candidates)
            else:
                yield "record", {"user_id": user_id, **value}


def load_json_file(path: Path) -> Iterator[Any]:
    with path.open("r", encoding="utf-8") as stream:
        obj = json.load(stream)
    yield from (payload for _, payload in events_from_json_object(obj))


def load_csv_file(path: Path) -> Iterator[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if reader.fieldnames is None:
            return
        for row in reader:
            yield {key: value for key, value in row.items() if key is not None}


def load_shard_events(path: str | Path) -> Iterator[tuple[str, Any]]:
    """Load one shard and preserve explicit empty-user events."""
    shard_path = Path(path)
    suffix = shard_path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with shard_path.open("r", encoding="utf-8") as stream:
            for record in iter_jsonl(stream):
                yield from events_from_json_object(record)
    elif suffix == ".json":
        with shard_path.open("r", encoding="utf-8") as stream:
            obj = json.load(stream)
        yield from events_from_json_object(obj)
    elif suffix in (".csv", ".tsv", ".tab", ".txt"):
        for record in load_csv_file(shard_path):
            yield "record", record
    else:
        # Unknown suffixes are treated as JSONL because shard files commonly use
        # nonstandard extensions in streaming pipelines.
        with shard_path.open("r", encoding="utf-8") as stream:
            for record in iter_jsonl(stream):
                yield from events_from_json_object(record)


def load_shard(path: str | Path) -> Iterator[Any]:
    """Load one shard as flat candidate records."""
    for event_type, payload in load_shard_events(path):
        if event_type == "record":
            yield payload


def load_stdin_jsonl() -> Iterator[dict[str, Any]]:
    yield from iter_jsonl(sys.stdin)


def load_stdin_events() -> Iterator[tuple[str, Any]]:
    for record in iter_jsonl(sys.stdin):
        yield from events_from_json_object(record)


def write_json_report(path: str | Path, report: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
