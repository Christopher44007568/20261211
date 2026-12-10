#!/usr/bin/env python3
"""Run the three small example shards through the public Huber API."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from huber import fit_shards  # noqa: E402
from huber.cli import read_shard  # noqa: E402


def main() -> int:
    shard_dir = Path(__file__).resolve().parent / "shards"
    paths = sorted(
        [*shard_dir.glob("*.csv"), *shard_dir.glob("*.tsv")],
        key=lambda path: path.name,
    )
    shards = [read_shard(str(path)) for path in paths]
    result = fit_shards(shards, tolerance=1e-15)
    print(f"Read {len(paths)} shard files:")
    for path, (values, weights) in zip(paths, shards):
        print(f"  {path.name}: {len(values)} records")
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    if not result.converged:
        print("example did not converge", file=sys.stderr)
        return 1
    if abs(result.location) > 5.0:
        print("example center was pulled by outliers", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
