#!/usr/bin/env python3
"""Independent acceptance checks for the chunk F1 aggregator.

Run with ``python3 acceptance.py``.  The script uses only the Python standard
library, compares the streaming aggregator against the full-sequence reference,
performs itemized boundary/duplicate/type checks, runs a one-million-token
throughput gate, and writes ``artifacts/acceptance-report.json``.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from chunk_f1 import ChunkF1Aggregator, Entity, evaluate_chunks, evaluate_entity_lists, evaluate_sequence
from chunk_f1.benchmark import benchmark_report, run_state_scaling_probe

ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"

checks: list[dict[str, Any]] = []


def check(name: str, operation: Callable[[], Any]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        detail = operation()
        result = {"name": name, "passed": True, "detail": detail, "seconds": time.perf_counter() - started}
        print(f"PASS {name} ({result['seconds']:.3f}s)")
    except Exception as exc:  # noqa: BLE001 - acceptance report must capture every failure
        result = {
            "name": name,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": time.perf_counter() - started,
        }
        print(f"FAIL {name}: {result['error']}", file=sys.stderr)
    checks.append(result)
    return result


def partition(labels: list[str], cuts: list[int], sequence_id: str = "seq") -> list[dict[str, Any]]:
    return [
        {
            "sequence_id": sequence_id,
            "start": left,
            "gold_labels": labels[left:right],
            "pred_labels": labels[left:right],
        }
        for left, right in zip(cuts, cuts[1:])
    ]


def make_paired_chunks(gold: list[Any], pred: list[Any], cuts: list[int], sequence_id: str = "seq") -> list[dict[str, Any]]:
    return [
        {
            "sequence_id": sequence_id,
            "start": left,
            "gold_labels": gold[left:right],
            "pred_labels": pred[left:right],
        }
        for left, right in zip(cuts, cuts[1:])
    ]


def stream_chunks(chunks: list[dict[str, Any]], scheme: str = "auto"):
    aggregator = ChunkF1Aggregator(scheme=scheme)
    for chunk in chunks:
        aggregator.add_chunk(chunk)
    return aggregator, aggregator.finish()


def hard_cross_boundary() -> dict[str, Any]:
    gold = ["B-PER", "I-PER", "O", "O", "B-LOC", "I-LOC", "I-LOC", "O"]
    pred = gold[:]
    cuts = [0, 2, 5, 8]
    chunks = make_paired_chunks(gold, pred, cuts)
    _, streamed = stream_chunks(chunks)
    reference, audit = evaluate_chunks(chunks, audit=True)
    assert (streamed.gold_entities, streamed.predicted_entities, streamed.true_positives) == (2, 2, 2)
    assert streamed.f1 == reference.f1 == 1.0
    matched = sorted(entity.key for entity in audit[0].matched)
    assert matched == [("seq", 0, 2, "PER"), ("seq", 4, 7, "LOC")], matched
    return {"matched_entities": [list(key) for key in matched], "f1": streamed.f1}


def every_token_boundaries() -> dict[str, Any]:
    labels = ["B-PER", "I-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"]
    reference = evaluate_sequence(labels, labels)
    aggregator = ChunkF1Aggregator()
    for index, tag in enumerate(labels):
        aggregator.add([tag], [tag], sequence_id="seq", start=index, chunk_id=f"token-{index}")
    streamed = aggregator.finish()
    assert (streamed.gold_entities, streamed.predicted_entities, streamed.true_positives) == (
        reference.gold_entities,
        reference.predicted_entities,
        reference.true_positives,
    )
    return {"tokens": len(labels), "entities": streamed.gold_entities}


def type_error() -> dict[str, Any]:
    gold = ["B-PER", "I-PER", "O"]
    pred = ["B-LOC", "I-LOC", "O"]
    report, audit = evaluate_sequence(gold, pred, sequence_id="type", audit=True)
    _, streamed = stream_chunks(make_paired_chunks(gold, pred, [0, 1, 2, 3]))
    assert report.true_positives == streamed.true_positives == 0
    assert report.f1 == streamed.f1 == 0.0
    assert len(audit.type_mismatches) == 1
    mismatch = audit.type_mismatches[0]
    assert (mismatch.gold_labels, mismatch.predicted_labels) == (("PER",), ("LOC",))
    return {"type_mismatch": mismatch.to_dict()}


def duplicates() -> dict[str, Any]:
    entity = Entity("doc", 3, 7, "PER")
    report = evaluate_entity_lists([entity, entity, entity], [entity, entity])
    assert (report.gold_entities, report.predicted_entities, report.true_positives) == (1, 1, 1)
    _, audit = evaluate_sequence(None, None, gold_entities=[entity, entity], pred_entities=[entity], audit=True)
    assert audit.duplicate_gold_keys == 1
    assert audit.duplicate_predicted_keys == 0

    labels = ["B-PER", "I-PER", "O"]
    chunk = {"sequence_id": "dup", "start": 0, "chunk_id": "c1", "gold_labels": labels, "pred_labels": labels}
    aggregator = ChunkF1Aggregator(deduplicate_chunk_ids=True)
    aggregator.add_chunk(chunk)
    aggregator.add_chunk(dict(chunk))
    streamed = aggregator.finish()
    assert streamed.gold_entities == streamed.true_positives == 1
    return {"entity_report": report.to_dict(), "duplicate_audit": audit.to_dict()}


def missing_labels() -> dict[str, Any]:
    missing = ["B-PER", None, "", "O", "B-LOC", None]
    outside = ["B-PER", "O", "O", "O", "B-LOC", "O"]
    reference_missing = evaluate_sequence(missing, missing)
    reference_outside = evaluate_sequence(outside, outside)
    assert (reference_missing.gold_entities, reference_missing.true_positives) == (2, 2)
    assert reference_missing.to_dict()["f1"] == reference_outside.to_dict()["f1"]
    _, streamed = stream_chunks(make_paired_chunks(missing, missing, [0, 2, 4, 6]))
    assert streamed.gold_entities == 2 and streamed.true_positives == 2
    return {"missing_values": ["None", "empty-string"], "entities": streamed.gold_entities}


def interleaved_sequences() -> dict[str, Any]:
    gold_a = ["B-PER", "I-PER", "O"]
    gold_b = ["B-LOC", "I-LOC", "O"]
    chunks = [
        {"sequence_id": "A", "start": 0, "gold_labels": gold_a[:1], "pred_labels": gold_a[:1]},
        {"sequence_id": "B", "start": 0, "gold_labels": gold_b[:1], "pred_labels": gold_b[:1]},
        {"sequence_id": "A", "start": 1, "gold_labels": gold_a[1:2], "pred_labels": gold_a[1:2]},
        {"sequence_id": "B", "start": 1, "gold_labels": gold_b[1:2], "pred_labels": gold_b[1:2]},
        {"sequence_id": "A", "start": 2, "gold_labels": gold_a[2:], "pred_labels": gold_a[2:]},
        {"sequence_id": "B", "start": 2, "gold_labels": gold_b[2:], "pred_labels": gold_b[2:]},
    ]
    _, report = stream_chunks(chunks)
    assert report.sequences == 2
    assert report.gold_entities == 2 and report.true_positives == 2
    assert set(report.by_label) == {"PER", "LOC"}
    return report.to_dict()


def random_differential() -> dict[str, Any]:
    rng = random.Random(50073)
    types = ["PER", "LOC", "ORG", "MISC"]
    trials = 500
    max_n = 0
    for trial in range(trials):
        n = rng.randrange(0, 300)
        max_n = max(max_n, n)
        gold: list[Any] = []
        while len(gold) < n:
            if rng.random() < 0.68:
                length = min(rng.randint(1, 8), n - len(gold))
                label_type = rng.choice(types)
                gold.append(f"B-{label_type}")
                gold.extend(f"I-{label_type}" for _ in range(length - 1))
            else:
                gold.append("O")
        gold = gold[:n]
        predicted: list[Any] = []
        for tag in gold:
            roll = rng.random()
            if isinstance(tag, str) and tag.startswith("B-") and roll < 0.14:
                predicted.append(f"B-{rng.choice(types)}")
            elif isinstance(tag, str) and tag.startswith("I-") and roll < 0.14:
                predicted.append(f"I-{rng.choice(types)}")
            elif tag == "O" and roll < 0.10:
                predicted.append(rng.choice(["B-PER", "I-LOC", "B-ORG", "I-MISC"]))
            elif roll < 0.025:
                predicted.append(None)
            else:
                predicted.append(tag)
        gold = [None if rng.random() < 0.025 else tag for tag in gold]
        scheme = rng.choice(["auto", "bio", "bioes"])
        reference = evaluate_sequence(gold, predicted, scheme=scheme)
        cuts = sorted({0, n, *(rng.randrange(n + 1) for _ in range(rng.randrange(1, 9)))})
        chunks = make_paired_chunks(gold, predicted, cuts)
        _, streamed = stream_chunks(chunks, scheme=scheme)
        assert (
            streamed.gold_entities,
            streamed.predicted_entities,
            streamed.true_positives,
            round(streamed.f1, 12),
        ) == (
            reference.gold_entities,
            reference.predicted_entities,
            reference.true_positives,
            round(reference.f1, 12),
        ), trial
        reassembled = evaluate_chunks(chunks, scheme=scheme)
        assert reassembled.true_positives == reference.true_positives
    return {"trials": trials, "max_sequence_tokens": max_n, "all_partitions_matched": True}


def cli_end_to_end() -> dict[str, Any]:
    labels = ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"]
    chunks = make_paired_chunks(labels, labels, [0, 2, 4, 6])
    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "chunks.json"
        output_path = Path(directory) / "report.json"
        input_path.write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, "-m", "chunk_f1.cli", "eval", str(input_path), "--output", str(output_path), "--check-parity", "--audit"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["counts_match"] is True
        assert report["streaming"]["true_positives"] == 2
        return {"returncode": completed.returncode, "report_records": report["record_count"]}


def state_budget() -> dict[str, Any]:
    probe = run_state_scaling_probe(active_sequences=5000)
    assert probe["frontier_records_within_twice_active_sequences"]
    assert probe["boundary_records_within_twice_active_sequences"]

    tracemalloc.start()
    aggregator = ChunkF1Aggregator()
    active_sequences = 4000
    for index in range(active_sequences):
        sequence_id = f"memory-seq-{index:06d}"
        fragment = ["B-PER", "I-PER"]
        aggregator.add(fragment, fragment, sequence_id=sequence_id, start=0)
    current, peak = tracemalloc.get_traced_memory()
    snapshot = aggregator.state_snapshot()
    tracemalloc.stop()
    return {
        "structural_probe": probe,
        "tracemalloc_current_bytes": current,
        "tracemalloc_peak_bytes": peak,
        "bytes_per_active_sequence_current": current / active_sequences,
        "snapshot": snapshot,
    }


def performance_gate() -> dict[str, Any]:
    report = benchmark_report(tokens=1_000_000, chunk_sizes=(4096, 1024, 256), repeats=3)
    primary = next(item for item in report["throughput"] if item["chunk_size"] == 1024)
    assert primary["gate_passed"], primary
    return report


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    check("cross_boundary_identity", hard_cross_boundary)
    check("every_token_chunking", every_token_boundaries)
    check("type_error_exact_label", type_error)
    check("duplicate_entities", duplicates)
    check("missing_labels", missing_labels)
    check("interleaved_sequence_identity", interleaved_sequences)
    check("random_differential_500", random_differential)
    check("cli_end_to_end", cli_end_to_end)
    check("state_budget", state_budget)
    performance_result = check("million_token_performance_gate", performance_gate)

    performance_report = performance_result.get("detail") if performance_result["passed"] else None
    report = {
        "uid": "5-0073",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "checks": checks,
        "passed_checks": sum(item["passed"] for item in checks),
        "total_checks": len(checks),
        "all_passed": all(item["passed"] for item in checks),
        "performance": performance_report,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {REPORT_PATH}")
    print(f"Acceptance {report['passed_checks']}/{report['total_checks']} checks passed")
    if performance_report:
        for item in performance_report["throughput"]:
            print(
                f"bench chunk={item['chunk_size']}: median "
                f"{item['median_tokens_per_second']:,.0f} tokens/s "
                f"gate={item['gate_passed']}"
            )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
