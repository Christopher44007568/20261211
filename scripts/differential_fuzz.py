#!/usr/bin/env python3
"""Deterministic differential fuzzing for the TOML streaming CLI."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import acceptance as acc  # noqa: E402


def quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def scalar(rng: random.Random) -> str:
    kind = rng.randrange(12)
    if kind == 0:
        return str(rng.randint(-10**12, 10**12))
    if kind == 1:
        return str(rng.randint(0, 10**9))
    if kind == 2:
        return rng.choice(
            [
                "0x" + format(rng.randint(0, 0xFFFFFFFF), "X"),
                "0o" + format(rng.randint(0, 0o7777), "o"),
                "0b" + format(rng.randint(0, 1023), "b"),
            ]
        )
    if kind == 3:
        return str(rng.choice([1.5, 0.0, -2.25, 1e3, 3.14159, -0.5e2]))
    if kind == 4:
        return rng.choice(["true", "false"])
    if kind == 5:
        return quoted(
            rng.choice(
                [
                    "simple",
                    "with # hash",
                    'quote"',
                    "unicode 键 😀",
                    "line\nbreak",
                    "tab\tvalue",
                ]
            )
        )
    if kind == 6:
        return "'" + rng.choice(["literal", "raw # x", "cafe"]) + "'"
    if kind == 7:
        return '"""\n' + rng.choice(["multi line", "# not comment", 'quote "']) + '\n"""'
    if kind == 8:
        return rng.choice(["1979-05-27", "2024-02-29", "2000-02-29"])
    if kind == 9:
        return rng.choice(["07:32:00", "07:32:00.123456", "23:59:59.9"])
    if kind == 10:
        return rng.choice(
            [
                "1979-05-27T07:32:00Z",
                "1979-05-27T07:32:00.123-08:00",
                "2024-01-02 03:04:05+08:00",
                "2024-01-02T03:04:05",
            ]
        )
    values = [scalar(rng) for _ in range(rng.randint(0, 5))]
    return "[" + ", ".join(values) + "]"


def generate_document(seed: int) -> bytes:
    rng = random.Random(99173 + seed)
    lines = [
        "# generated differential document",
        f"root_{seed}_a = {scalar(rng)}",
        f"root_{seed}_b = {scalar(rng)}",
    ]

    for table in range(rng.randint(1, 5)):
        table_name = f"t{seed}_{table}"
        lines.append(f"[{table_name}]")
        for field in range(rng.randint(1, 5)):
            lines.append(f"f{field} = {scalar(rng)}")
        if rng.random() < 0.7:
            lines.append(f"[{table_name}.nested]")
            lines.append(f"value = {scalar(rng)}")
            items = ", ".join(scalar(rng) for _ in range(rng.randint(0, 4)))
            lines.append(f"items = [{items}]")

    for array_index in range(rng.randint(1, 4)):
        array_name = f"items{seed}_{array_index}"
        for element in range(rng.randint(1, 4)):
            lines.append(f"[[{array_name}]]")
            lines.append(f"id = {element}")
            lines.append(f"name = {quoted(f'{array_name}-{element}')}")
            lines.append(f"meta = {scalar(rng)}")
            if rng.random() < 0.8:
                for hop in range(rng.randint(1, 3)):
                    lines.append(f"[[{array_name}.hops]]")
                    lines.append(f"host = {quoted(f'host-{element}-{hop}')}")
                    lines.append(f"port = {rng.randint(1, 65535)}")

    lines.append(
        f"inline_{seed} = {{ x = {rng.randint(0, 9)}, y = {quoted('ok')}, "
        f"nested = {{ z = {rng.choice(['true', 'false'])} }} }}"
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=128)
    args = parser.parse_args()

    cli = acc.build_cli()
    failures: list[dict[str, object]] = []
    chunk_sizes = (1, 7, 64)

    for seed in range(args.docs):
        data = generate_document(seed)
        whole = acc.run_cli(cli, data)
        if whole.returncode != 0:
            failures.append(
                {
                    "seed": seed,
                    "stage": "parse",
                    "error": whole.stderr.decode("utf-8", errors="replace"),
                }
            )
            continue

        events = acc.parse_jsonl(whole.stdout)
        try:
            reconstructed = acc.build_model(events)
            reference = acc.tomllib_loads(data)
            if reconstructed != reference:
                failures.append(
                    {
                        "seed": seed,
                        "stage": "model",
                        "parser": reconstructed,
                        "tomllib": reference,
                    }
                )
                continue
        except Exception as error:  # noqa: BLE001 - report any differential failure
            failures.append({"seed": seed, "stage": "compare", "error": repr(error)})
            continue

        for chunk_size in chunk_sizes:
            chunked = acc.run_cli(cli, data, chunk_size=chunk_size)
            if chunked.returncode != 0 or chunked.stdout != whole.stdout:
                failures.append(
                    {
                        "seed": seed,
                        "stage": "chunks",
                        "chunk_size": chunk_size,
                        "error": chunked.stderr.decode("utf-8", errors="replace"),
                    }
                )
                break

    report = {
        "status": "pass" if not failures else "fail",
        "docs": args.docs,
        "chunk_sizes": chunk_sizes,
        "failures": failures[:10],
        "failure_count": len(failures),
    }
    report_path = ROOT / "artifacts" / "differential-fuzz-report.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    if failures:
        print(f"DIFFERENTIAL FUZZ FAILED: {len(failures)} failures; report {report_path}")
        print(json.dumps(failures[:3], ensure_ascii=False, indent=2, default=str)[:12000])
        return 1
    print(f"DIFFERENTIAL FUZZ PASSED: {args.docs} documents; report {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
