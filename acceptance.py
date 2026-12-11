#!/usr/bin/env python3
"""End-to-end acceptance for the multi-state transition statistics project."""

from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

from state_transitions import Shard, TransitionCounter, compute_transitions
from state_transitions.benchmark import run_benchmark
from state_transitions.reference import compare_reports, reference_transition_counts


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_hand_example() -> dict:
    sequence = ["A", "A", "B", "A", "C", "B"]
    report = compute_transitions([sequence], min_row_support=1)
    expected = {
        ("A", "A"): 1,
        ("A", "B"): 1,
        ("A", "C"): 1,
        ("B", "A"): 1,
        ("C", "B"): 1,
    }
    actual = {(edge.source, edge.target): edge.count for edge in report.edges}
    errors = []
    if actual != expected:
        errors.append(f"count matrix mismatch: expected {expected}, got {actual}")

    expected_probabilities = {
        ("A", "A"): 1 / 3,
        ("A", "B"): 1 / 3,
        ("A", "C"): 1 / 3,
        ("B", "A"): 1.0,
        ("C", "B"): 1.0,
    }
    for (source, target), expected_probability in expected_probabilities.items():
        actual_probability = report.probability(source, target)
        if actual_probability is None or abs(actual_probability - expected_probability) > 1e-15:
            errors.append(
                f"probability mismatch for {source}->{target}: "
                f"expected {expected_probability}, got {actual_probability}"
            )

    return {
        "passed": not errors,
        "errors": errors,
        "counts": {f"{source}->{target}": count for (source, target), count in expected.items()},
        "final_status": report.status,
    }


def check_contract_cases() -> dict:
    errors: list[str] = []
    details: dict[str, object] = {}

    # Missing states interrupt adjacency and never become a default state.
    counter = TransitionCounter()
    counter.add_sequence(["A", "B", None, "C", "A"])
    report = counter.report()
    if report.missing_count != 1:
        errors.append(f"missing_count expected 1, got {report.missing_count}")
    if report.edge_count_for("A", "B") != 1 or report.edge_count_for("C", "A") != 1:
        errors.append("missing-sequence edge counts are incorrect")
    if None in report.states or "UNKNOWN" in report.states:
        errors.append("missing value was inserted into the canonical state set")
    details["missing_break_edges"] = [
        f"{edge.source}->{edge.target}:{edge.count}" for edge in report.edges
    ]

    try:
        TransitionCounter(missing_policy="error").add_sequence(["A", None])
    except Exception:
        pass
    else:
        errors.append("missing_policy='error' did not raise")

    explicit = TransitionCounter(missing_policy="explicit")
    explicit.add_sequence(["A", None, "B"])
    explicit_report = explicit.report()
    if explicit_report.edge_count_for("A", None) != 1 or explicit_report.edge_count_for(None, "B") != 1:
        errors.append("explicit missing-state policy did not preserve its two edges")
    details["explicit_missing_edges"] = [
        f"{edge.source!r}->{edge.target!r}:{edge.count}" for edge in explicit_report.edges
    ]

    # Empty shards and empty sequences are no-ops with an explicit empty state.
    empty = TransitionCounter()
    empty.add_shard(Shard())
    empty.add_shard(Shard(sequences=[], mapping={"raw": "canonical"}))
    empty_report = empty.report()
    if empty_report.state_count != 0 or empty_report.distinct_edge_count != 0:
        errors.append("empty shard created state or edges")
    if empty_report.status != "empty_transitions":
        errors.append(f"empty report status is {empty_report.status}")

    # A one-observation sequence has no cross-state transition.
    single = compute_transitions([["ONLY"]])
    if single.distinct_edge_count != 0 or single.probability("ONLY", "ONLY") is not None:
        errors.append("single observation generated a false edge/probability")
    repeated_single = compute_transitions([["ONLY", "ONLY", "ONLY"]])
    if repeated_single.edge_count_for("ONLY", "ONLY") != 2:
        errors.append("repeated same-state sequence did not count real self loops")
    if any(target != "ONLY" for edge in repeated_single.edges for target in [edge.target]):
        errors.append("single-state sequence generated a cross-state edge")

    # Same raw label in different shard maps must not be globally merged by name.
    renamed = TransitionCounter()
    renamed.add_shard(
        Shard(sequences=[["x", "y"]], mapping={"x": "A", "y": "C"}, shard_id="a")
    )
    renamed.add_shard(
        Shard(sequences=[["x", "z"]], mapping={"x": "B", "z": "C"}, shard_id="b")
    )
    renamed_report = renamed.report()
    if renamed_report.edge_count_for("A", "C") != 1:
        errors.append("shard map A->C count wrong")
    if renamed_report.edge_count_for("B", "C") != 1:
        errors.append("shard map B->C count wrong")
    if "x" in renamed_report.states:
        errors.append("raw same-name label leaked into canonical matrix")

    # Renaming canonical labels copies the same matrix and probabilities.
    base = compute_transitions([["A", "B", "A", "C", "B", "A"]], min_row_support=1)
    renamed_report = base.renamed({"A": "alpha", "B": "beta", "C": "gamma"})
    for source, target in [("A", "A"), ("A", "B"), ("A", "C"), ("B", "A"), ("C", "B")]:
        new_source = {"A": "alpha", "B": "beta", "C": "gamma"}[source]
        new_target = {"A": "alpha", "B": "beta", "C": "gamma"}[target]
        if renamed_report.edge_count_for(new_source, new_target) != base.edge_count_for(source, target):
            errors.append(f"rename changed count for {source}->{target}")
        if abs(
            (renamed_report.probability(new_source, new_target) or 0.0)
            - (base.probability(source, target) or 0.0)
        ) > 1e-15:
            errors.append(f"rename changed probability for {source}->{target}")

    # Simultaneous direct edges at the same timestamp are separate real edges.
    simultaneous = TransitionCounter()
    simultaneous.add_transitions(
        [
            {"from_state": "A", "to_state": "B", "timestamp": 1},
            {"source": "A", "target": "B", "timestamp": 1},
            {"from": "B", "to": "C", "timestamp": 1},
        ]
    )
    simultaneous_report = simultaneous.report()
    if simultaneous_report.edge_count_for("A", "B") != 2:
        errors.append("simultaneous edges were deduplicated incorrectly")
    if simultaneous_report.edge_count_for("B", "C") != 1:
        errors.append("simultaneous B->C edge missing")

    # Duplicate event IDs are idempotent; ordinary repeated edges still count.
    idempotent = TransitionCounter()
    idempotent.add_transition("A", "B", event_id="same")
    if idempotent.add_transition("A", "B", event_id="same") != 0:
        errors.append("duplicate event id was counted again")
    idempotent.add_transition("A", "B")
    if idempotent.report().edge_count_for("A", "B") != 2:
        errors.append("legitimate repeated transition was suppressed")

    details["errors"] = errors
    return {"passed": not errors, "errors": errors, "details": details}


def check_differential_and_shards() -> dict:
    rng = random.Random(50061)
    labels = ["A", "B", "C", "D", "E"]
    max_error = 0.0
    case_count = 120
    all_errors: list[str] = []

    for case_index in range(case_count):
        sequences = []
        for _ in range(rng.randint(1, 10)):
            sequence = []
            for _ in range(rng.randint(1, 60)):
                roll = rng.random()
                if roll < 0.08:
                    sequence.append(None)
                elif roll < 0.13:
                    sequence.append("")
                else:
                    sequence.append(rng.choice(labels))
            sequences.append(sequence)

        actual = compute_transitions(sequences, missing_policy="break")
        expected_edges, expected_totals, _, expected_missing = reference_transition_counts(
            sequences, missing_policy="break"
        )
        errors = compare_reports(actual, expected_edges, expected_totals, probability_tolerance=1e-12)
        if errors:
            all_errors.append(f"case {case_index}: {errors[:3]}")
        if actual.missing_count != expected_missing:
            all_errors.append(f"case {case_index}: missing count mismatch")
        for edge in actual.edges:
            if edge.probability is not None:
                expected = edge.count / actual.row_totals[edge.source]
                max_error = max(max_error, abs(edge.probability - expected))

    # Shuffle whole sequences across shards and merge independent counters.
    sequences = [
        [rng.choice(labels) for _ in range(rng.randint(2, 40))]
        for _ in range(40)
    ]
    expected = compute_transitions(sequences)
    shuffled = sequences[:]
    rng.shuffle(shuffled)
    merged = TransitionCounter()
    for index in range(0, len(shuffled), 5):
        merged.add_sequences(shuffled[index : index + 5])
    shard_report = merged.report()
    shard_errors = compare_reports(
        shard_report,
        {(e.source, e.target): e.count for e in expected.edges},
        dict(expected.row_totals),
    )
    all_errors.extend(f"shard merge: {error}" for error in shard_errors[:5])

    # Split one sequence without duplicating the boundary state and supply a
    # recovery point for the edge crossing the shard boundary.
    full = ["A", "B", "C", "D", "E", "A", "C"]
    split_counter = TransitionCounter()
    split_counter.add_shard(Shard(sequences=[full[:4]], shard_id="recovery-1"))
    split_counter.add_shard(
        Shard(sequences=[full[4:]], prefixes={0: full[3]}, shard_id="recovery-2")
    )
    split_report = split_counter.report()
    full_report = compute_transitions([full])
    split_errors = compare_reports(
        split_report,
        {(e.source, e.target): e.count for e in full_report.edges},
        dict(full_report.row_totals),
    )
    all_errors.extend(f"recovery split: {error}" for error in split_errors)

    # Checkpoint serialization and continuation must reproduce the full matrix.
    with tempfile.TemporaryDirectory() as temporary_directory:
        checkpoint_path = Path(temporary_directory) / "checkpoint.json"
        first = TransitionCounter(min_row_support=1)
        first.add_sequence(full[:4])
        first.save_checkpoint(checkpoint_path)
        restored = TransitionCounter.from_checkpoint(checkpoint_path)
        restored.add_sequence(full[4:], resume_from=full[3])
        checkpoint_report = restored.report()
        checkpoint_errors = compare_reports(
            checkpoint_report,
            {(e.source, e.target): e.count for e in full_report.edges},
            dict(full_report.row_totals),
        )
        all_errors.extend(f"checkpoint: {error}" for error in checkpoint_errors)

    return {
        "passed": not all_errors,
        "errors": all_errors[:20],
        "differential_cases": case_count,
        "max_internal_probability_error": max_error,
        "shard_and_recovery_equivalence": not any(
            item.startswith(("shard merge", "recovery split", "checkpoint")) for item in all_errors
        ),
    }


def check_cli_sample() -> dict:
    sample_input = ROOT / "examples" / "sequences.jsonl"
    output = ARTIFACTS / "transition-report.json"
    started = time.perf_counter()
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "state_transitions",
            "compute",
            "--input",
            str(sample_input),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        return {
            "passed": False,
            "returncode": process.returncode,
            "stderr": process.stderr[-2000:],
            "elapsed_seconds": elapsed,
        }
    report = json.loads(output.read_text(encoding="utf-8"))
    required_edges = {("A", "B"): 4, ("B", "A"): 2, ("B", "C"): 2, ("C", "A"): 2, ("A", "C"): 1}
    errors = []
    for (source, target), expected_count in required_edges.items():
        actual_count = report["count_matrix"].get(source, {}).get(target, 0)
        if actual_count != expected_count:
            errors.append(f"CLI edge {source}->{target}: expected {expected_count}, got {actual_count}")
    return {
        "passed": not errors,
        "errors": errors,
        "returncode": 0,
        "elapsed_seconds": elapsed,
        "report": str(output),
        "transition_count": report["transition_count"],
        "distinct_edge_count": report["distinct_edge_count"],
    }


def main() -> int:
    started_at = utc_now()
    report: dict[str, object] = {
        "started_at": started_at,
        "finished_at": None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "package": "multi-state-transition-stats",
        "checks": {},
    }
    checks = report["checks"]  # type: ignore[assignment]

    unittest_log = ARTIFACTS / "unittest.log"
    unit_process = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    unittest_log.write_text(unit_process.stdout + "\n" + unit_process.stderr, encoding="utf-8")
    unit_tail = (unit_process.stdout + unit_process.stderr).strip().splitlines()[-12:]
    checks["unit_tests"] = {
        "passed": unit_process.returncode == 0,
        "returncode": unit_process.returncode,
        "log": str(unittest_log),
        "tail": unit_tail,
    }

    checks["hand_example"] = check_hand_example()
    checks["contract_cases"] = check_contract_cases()
    checks["differential_and_shards"] = check_differential_and_shards()
    checks["cli_sample"] = check_cli_sample()

    benchmark = run_benchmark(
        transitions=1_500_000,
        state_count=64,
        rounds=5,
        threshold=1_500_000,
    )
    benchmark_path = ARTIFACTS / "benchmark-report.json"
    benchmark_path.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
    scenario_summary = []
    for scenario in benchmark["scenarios"]:
        scenario_summary.append(
            {
                "scenario": scenario["scenario"],
                "transition_count": scenario["transition_count"],
                "median_transitions_per_second": scenario["median_transitions_per_second"],
                "best_transitions_per_second": scenario["best_transitions_per_second"],
                "distinct_edge_count": scenario["distinct_edge_count"],
                "state_count": scenario["state_count"],
                "passed_median_gate": scenario["passed_median_gate"],
            }
        )
    checks["throughput"] = {
        "passed": all(item["passed_median_gate"] for item in scenario_summary),
        "threshold_transitions_per_second": 1_500_000,
        "benchmark_report": str(benchmark_path),
        "scenarios": scenario_summary,
        "minimum_median_rate": benchmark["minimum_median_rate"],
    }

    passed = all(bool(check["passed"]) for check in checks.values())
    report["ok"] = passed
    report["finished_at"] = utc_now()
    output_path = ARTIFACTS / "acceptance-report.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": passed, "report": str(output_path)}, ensure_ascii=False, indent=2))
    if not passed:
        for name, check in checks.items():
            if not check.get("passed"):
                print(f"FAILED: {name}")
                errors = check.get("errors")
                if errors:
                    for error in errors[:10]:
                        print(f"  - {error}")
        return 1
    print("All acceptance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
