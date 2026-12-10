#!/usr/bin/env python3
"""Command-line recovery scenario used by the end-to-end acceptance gate."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ._runtime import ensure_numpy

ensure_numpy()

from .recovery import DurableGroupClipper  # noqa: E402
from .scenarios import build_recovery_fixture, build_groups_for_step, load_fixture_arrays  # noqa: E402


def _state_dir(directory: Path) -> Path:
    return directory / "state"


def command_init(args: argparse.Namespace) -> int:
    metadata = build_recovery_fixture(args.directory, seed=args.seed, steps=args.steps)
    print(json.dumps({"initialized": str(args.directory), "groups": len(metadata["groups"])}))
    return 0


def _hard_crash(point: str, group, plan) -> None:  # noqa: ANN001
    if point == "after_apply" and group.group_id == "recovered-a":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(97)


def command_crash_a(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    arrays = load_fixture_arrays(directory)
    groups = build_groups_for_step(directory, arrays, 0)
    group_a = next(group for group in groups if group.group_id == "recovered-a")
    clipper = DurableGroupClipper(_state_dir(directory), fault_hook=_hard_crash)
    clipper.step_group(group_a, 0)
    print("crash hook did not fire", file=sys.stderr)
    return 2


def command_resume(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    arrays = load_fixture_arrays(directory)
    metadata = json.loads((directory / "groups.json").read_text(encoding="utf-8"))
    steps = int(metadata["steps"])

    current_groups = build_groups_for_step(directory, arrays, 0)
    by_id = {group.group_id: group for group in current_groups}
    clipper = DurableGroupClipper(_state_dir(directory))
    all_records = []

    for step in range(steps):
        if step > 0:
            step_groups = build_groups_for_step(directory, arrays, step)
            for group in step_groups:
                current = by_id[group.group_id]
                current.grads = group.grads
        for group in current_groups:
            record = clipper.step_group(group, step)
            all_records.append(record.to_dict())

    final_arrays: dict[str, object] = {}
    for group in current_groups:
        for index, parameter in enumerate(group.params):
            final_arrays[f"param__{group.group_id}__{index}"] = parameter
        for index, gradient in enumerate(group.grads):
            final_arrays[f"grad__{group.group_id}__{index}"] = gradient

    import numpy as np

    np.savez(directory / "final.npz", **final_arrays)
    (directory / "records.json").write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"resumed": True, "records": len(all_records), "directory": str(directory)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Durable group clipper recovery scenario")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--directory", required=True, type=Path)
    init_parser.add_argument("--seed", type=int, default=20261211)
    init_parser.add_argument("--steps", type=int, default=3)
    init_parser.set_defaults(func=command_init)

    crash_parser = subparsers.add_parser("crash-a")
    crash_parser.add_argument("--directory", required=True, type=Path)
    crash_parser.set_defaults(func=command_crash_a)

    resume_parser = subparsers.add_parser("resume")
    resume_parser.add_argument("--directory", required=True, type=Path)
    resume_parser.set_defaults(func=command_resume)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
