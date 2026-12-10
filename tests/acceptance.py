#!/usr/bin/env python3
"""End-to-end acceptance checks for the smiles-stream CLI.

The script uses only the Python standard library. It exercises the built CLI
as an external caller and compares whole-string and chunked output byte for
byte after JSON serialization.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "smiles_cli"
ARTIFACTS = ROOT / "artifacts"


class AcceptanceFailure(RuntimeError):
    pass


def run_cli(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    if not BINARY.exists():
        raise AcceptanceFailure(f"missing CLI binary: {BINARY}; run make first")
    return subprocess.run(
        [str(BINARY), *args],
        cwd=ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )


def parse_json_output(completed: subprocess.CompletedProcess[str]) -> dict:
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AcceptanceFailure(
            f"CLI did not emit JSON. rc={completed.returncode} "
            f"stdout={completed.stdout[:500]!r} stderr={completed.stderr[:500]!r}"
        ) from exc


def expect_parse(smiles: str, *, chunk_size: int | None = None) -> dict:
    args = ["parse", "--smiles", smiles]
    if chunk_size is not None:
        args.extend(["--chunk-size", str(chunk_size)])
    completed = run_cli(*args)
    result = parse_json_output(completed)
    if completed.returncode != 0 or not result.get("ok"):
        raise AcceptanceFailure(
            f"expected valid SMILES {smiles!r}, got rc={completed.returncode} "
            f"result={json.dumps(result, ensure_ascii=False)[:1000]} "
            f"stderr={completed.stderr}"
        )
    return result


def expect_reject(smiles: str, code: str, offset: int) -> dict:
    completed = run_cli("parse", "--smiles", smiles)
    result = parse_json_output(completed)
    if completed.returncode == 0 or result.get("ok"):
        raise AcceptanceFailure(f"expected rejection for {smiles!r}, got {result}")
    error = result["error"]
    if error["code"] != code or error["offset"] != offset:
        raise AcceptanceFailure(
            f"{smiles!r}: expected {code}@{offset}, got {error['code']}@{error['offset']}"
        )
    return result


def check_basic_states() -> None:
    empty = expect_parse("")
    whitespace = expect_parse(" \t\n\r")
    single = expect_parse("C")

    assert empty["counts"] == {"atoms": 0, "bonds": 0, "rings": 0, "molecules": 0}
    assert whitespace["counts"]["atoms"] == 0
    assert single["counts"] == {"atoms": 1, "bonds": 0, "rings": 0, "molecules": 1}
    assert empty["fingerprint"] != single["fingerprint"]
    assert json.dumps(empty, sort_keys=True) != json.dumps(single, sort_keys=True)

    water = expect_parse("[2H]O[2H]")
    assert water["counts"]["atoms"] == 3
    assert water["counts"]["bonds"] == 2
    atoms = water["graph"]["atoms"]
    assert atoms[0]["isotope"] == 2 and atoms[0]["atomic_number"] == 1
    assert atoms[2]["isotope"] == 2


def check_feature_graphs() -> None:
    benzene = expect_parse("c1ccccc1")
    assert benzene["counts"] == {"atoms": 6, "bonds": 6, "rings": 1, "molecules": 1}
    assert all(atom["aromatic"] for atom in benzene["graph"]["atoms"])
    assert all(bond["type"] == "aromatic" for bond in benzene["graph"]["bonds"])
    ring = benzene["graph"]["rings"][0]
    assert ring["label"] == 1 and ring["opening_atom"] == 0 and ring["closing_atom"] == 5

    reuse = expect_parse("C1CC1C1CC1")
    assert reuse["counts"] == {"atoms": 6, "bonds": 7, "rings": 2, "molecules": 1}
    assert [ring["label"] for ring in reuse["graph"]["rings"]] == [1, 1]
    assert [(ring["opening_atom"], ring["closing_atom"]) for ring in reuse["graph"]["rings"]] == [
        (0, 2),
        (3, 5),
    ]

    percent = expect_parse("C%10CC%10")
    assert percent["graph"]["rings"][0]["label"] == 10
    assert percent["graph"]["rings"][0]["opening_range"]["offset"] == 1
    assert percent["graph"]["rings"][0]["closing_range"]["offset"] == 6

    salts = expect_parse("[O-].[Na+]")
    assert salts["counts"]["molecules"] == 2
    assert [atom["charge"] for atom in salts["graph"]["atoms"]] == [-1, 1]

    stereo = expect_parse("C/C=C\\C")
    directions = [bond["direction"] for bond in stereo["graph"]["bonds"]]
    assert directions == ["up", "none", "down"]


def check_error_contract() -> None:
    expect_reject("C(C)(C)(C)(C)C", "invalid_valence", 0)
    expect_reject("C#C#C", "invalid_valence", 2)
    expect_reject("C1.C1", "open_ring_across_component", 2)
    expect_reject("C1CC1.C1", "unclosed_ring", 7)
    expect_reject("C1", "unclosed_ring", 1)
    expect_reject("C1CCCCC2", "unclosed_ring", 1)
    expect_reject("C(", "unclosed_branch", 1)
    expect_reject("C()", "empty_branch", 2)
    expect_reject("C)", "unexpected_close_paren", 1)
    expect_reject("[", "unclosed_bracket", 0)
    expect_reject("[13X]", "unknown_element", 3)
    expect_reject("C%1", "invalid_ring_number", 1)
    expect_reject(".C", "empty_component", 0)
    expect_reject("C.", "trailing_separator", 1)
    expect_reject("C..C", "empty_component", 2)
    expect_reject("C?", "invalid_character", 1)


def check_chunk_parity() -> int:
    samples = [
        "",
        "C",
        "[13C+2]",
        "[2H]O[2H]",
        "[C@@H]",
        "ClBr",
        "[O-].[Na+]",
        "c1ccccc1",
        "c1ccc2ccccc2c1",
        "C1CCCCC1",
        "C=1CCCCC1",
        "C1CCCCC=1",
        "C%10CC%10",
        "C1CC1C1CC1",
        "C1CC1.C1CC1",
        "CC(C)O",
        "CC(C(=O)O)N",
        "C/C=C\\C",
        "C[C@H](O)N",
        "[C@@H](O)(N)S",
        "[13CH3][N+](C)(C)C",
        "CS(=O)(=O)C",
        "P(=O)(O)(O)O",
        "C(C)(C)C",
        "C(C)(C)(C)(C)C",
        "C#C#C",
        "C(",
        "C)",
        "C()",
        "[",
        "[13X]",
        "C1",
        "C1.C1",
        ".C",
        "C.",
        "C?",
        "C%1",
    ]
    chunk_sizes = [1, 2, 3, 7, 16, 64, 4096]
    comparisons = 0
    for smiles in samples:
        whole = run_cli("parse", "--smiles", smiles)
        whole_text = whole.stdout
        # Error cases are compared by stable JSON too. The CLI exit status is
        # intentionally nonzero for invalid inputs.
        for chunk_size in chunk_sizes:
            chunked = run_cli("parse", "--smiles", smiles, "--chunk-size", str(chunk_size))
            if chunked.stdout != whole_text:
                raise AcceptanceFailure(
                    f"chunk parity mismatch for {smiles!r} chunk={chunk_size}\n"
                    f"whole={whole_text[:1200]}\nchunked={chunked.stdout[:1200]}\n"
                    f"stderr={chunked.stderr}"
                )
            comparisons += 1
    return comparisons


def check_batch() -> None:
    lines = [
        "C",
        "c1ccccc1",
        "[O-].[Na+]",
        "C(C)(C)(C)(C)C",
        "C1.C1",
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".smiles", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(lines) + "\n")
        batch_path = Path(tmp.name)
    try:
        completed = run_cli("batch", "--file", str(batch_path))
        if completed.returncode != 0:
            raise AcceptanceFailure(f"batch failed: {completed.stderr}")
        records = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
        if len(records) != len(lines):
            raise AcceptanceFailure(f"batch returned {len(records)} records for {len(lines)} lines")
        expected_ok = [True, True, True, False, False]
        for index, (record, expected) in enumerate(zip(records, expected_ok, strict=True)):
            if record["input"] != lines[index]:
                raise AcceptanceFailure("batch input echo mismatch")
            if record["result"]["ok"] != expected:
                raise AcceptanceFailure(f"batch ok mismatch for {record['input']}: {record['result']}")
    finally:
        batch_path.unlink(missing_ok=True)


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    checks = 0
    check_basic_states()
    checks += 1
    check_feature_graphs()
    checks += 1
    check_error_contract()
    checks += 1
    parity_comparisons = check_chunk_parity()
    checks += parity_comparisons
    check_batch()
    checks += 1

    report = {
        "ok": True,
        "binary": str(BINARY),
        "cli_check_groups": 4,
        "chunk_output_comparisons": parity_comparisons,
        "standard_library_only": True,
    }
    report_path = ARTIFACTS / "acceptance-report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"acceptance passed: {checks} CLI/parity checks, report={report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AcceptanceFailure as exc:
        print(f"acceptance failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
