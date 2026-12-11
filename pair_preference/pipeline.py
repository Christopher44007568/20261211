"""Batch and shard entry points for the pairwise preference evaluator."""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Iterable, Iterator
from typing import Any

from .aggregator import PairPreferenceAccumulator, build_report
from .fastpath import ingest_canonical_mapping, ingest_canonical_tuple
from .model import EvaluationReport, EvaluatorConfig, IssueCounts
from .normalize import content_dedupe_key, parse_record


@dataclass(slots=True)
class BatchResult:
    report: EvaluationReport
    accumulator: PairPreferenceAccumulator
    diagnostics: IssueCounts
    dedupe_index_size: int


@dataclass(slots=True)
class IngestResult:
    accumulator: PairPreferenceAccumulator
    diagnostics: IssueCounts
    dedupe_index_size: int


def _dedupe_key(parsed_key: str | None, ballot: Any, policy: str, seen: set[str]) -> tuple[bool, str | None]:
    key = parsed_key
    if key is None and policy == "content":
        key = content_dedupe_key(ballot)
    if key is None:
        return False, None
    if key in seen:
        return True, key
    seen.add(key)
    return False, key


def process_records(
    records: Iterable[Any],
    config: EvaluatorConfig | None = None,
    *,
    dedupe_index: set[Any] | None = None,
) -> BatchResult:
    """Process one complete batch or one shard.

    When ``dedupe_index`` is supplied, it is shared across shards so the same
    vote delivered by multiple shards is counted once. When omitted, a
    call-local set is used and released when this function returns.
    """
    ingested = ingest_records(records, config, dedupe_index=dedupe_index)
    report = build_report(ingested.accumulator, ingested.diagnostics, config or EvaluatorConfig())
    return BatchResult(
        report=report,
        accumulator=ingested.accumulator,
        diagnostics=ingested.diagnostics,
        dedupe_index_size=ingested.dedupe_index_size,
    )


def ingest_records(
    records: Iterable[Any],
    config: EvaluatorConfig | None = None,
    *,
    dedupe_index: set[Any] | None = None,
) -> IngestResult:
    """Parse, deduplicate, and accumulate records without building a report."""
    config = config or EvaluatorConfig()
    accumulator = PairPreferenceAccumulator()
    diagnostics = IssueCounts()
    dedupe_enabled = config.deduplicate_votes and config.duplicate_policy != "none"
    seen = dedupe_index if dedupe_index is not None and dedupe_enabled else set()

    for record in records:
        diagnostics.records_seen += 1
        if isinstance(record, dict):
            handled = ingest_canonical_mapping(record, accumulator, diagnostics, seen, config)
            if handled:
                continue
        elif isinstance(record, tuple):
            handled = ingest_canonical_tuple(record, accumulator, diagnostics, seen, config)
            if handled:
                continue
        parsed = parse_record(record, config)
        if parsed.issue is not None or parsed.ballot is None:
            if parsed.issue is not None:
                diagnostics.add_issue(parsed.issue)
            else:
                diagnostics.add_issue("unparseable_record")
            continue

        ballot = parsed.ballot
        if dedupe_enabled:
            duplicate, _key = _dedupe_key(parsed.vote_key, ballot, config.duplicate_policy, seen)
            if duplicate:
                diagnostics.duplicate_votes += 1
                continue

        accumulator.add_ballot(ballot)
        diagnostics.valid_ballots += 1
        if ballot.canonical_outcome == "tie":
            diagnostics.tie_ballots += 1
        else:
            diagnostics.decisive_ballots += 1

    return IngestResult(
        accumulator=accumulator,
        diagnostics=diagnostics,
        dedupe_index_size=len(seen) if dedupe_enabled else 0,
    )


def analyze_records(
    records: Iterable[Any],
    config: EvaluatorConfig | None = None,
) -> BatchResult:
    """Run the delayed whole-batch evaluation and retain the accumulator."""
    return process_records(records, config)


def evaluate_records(
    records: Iterable[Any],
    config: EvaluatorConfig | None = None,
) -> EvaluationReport:
    """Evaluate an iterable of comparison records and return a report."""
    return process_records(records, config).report


def process_shard(
    shard: Iterable[Any],
    shard_index: int,
    config: EvaluatorConfig | None = None,
    dedupe_index: set[str] | None = None,
) -> BatchResult:
    result = process_records(shard, config, dedupe_index=dedupe_index)
    result.diagnostics.shard_count = 1
    result.report.shard_reports.append(
        {
            "shard_index": shard_index,
            "records_seen": result.diagnostics.records_seen,
            "valid_ballots": result.diagnostics.valid_ballots,
            "duplicate_votes": result.diagnostics.duplicate_votes,
            "missing_one_side": result.diagnostics.missing_one_side,
            "active_model_pairs": result.accumulator.active_pair_count,
        }
    )
    return result


def merge_batch_results(results: Iterable[BatchResult], config: EvaluatorConfig | None = None) -> EvaluationReport:
    """Merge shard results in any arrival order."""
    config = config or EvaluatorConfig()
    merged_accumulator = PairPreferenceAccumulator()
    merged_diagnostics = IssueCounts()
    shard_reports: list[dict[str, Any]] = []

    for result in results:
        merged_accumulator.merge(result.accumulator)
        merged_diagnostics.merge(result.diagnostics)
        shard_reports.extend(result.report.shard_reports)

    shard_reports.sort(key=lambda item: item.get("shard_index", 0))
    return build_report(merged_accumulator, merged_diagnostics, config, shard_reports)


def evaluate_shards(
    shards: Iterable[Iterable[Any]],
    config: EvaluatorConfig | None = None,
) -> EvaluationReport:
    """Evaluate out-of-order shards with a shared exact vote-key index."""
    config = config or EvaluatorConfig()
    shared_seen: set[str] = set()
    results: list[BatchResult] = []
    for shard_index, shard in enumerate(shards):
        results.append(process_shard(shard, shard_index, config, shared_seen))
    return merge_batch_results(results, config)


def iter_jsonl_records(path: str) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSON Lines file."""
    import json

    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"JSONL line {line_number} must contain an object")
            yield record
