#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hard_focus import (
    FocusCase,
    FocusConfig,
    FocalTrainingEngine,
    centralized_reference,
)


def main() -> None:
    class_count = 4
    cases = (
        FocusCase("head-easy", 0, (5.4, -3.0, 0.5, 0.0), 1.0, "node-2"),
        FocusCase("confident-wrong", 1, (-5.0, 1.0, 6.2, 0.0), 1.0, "node-0"),
        FocusCase("long-tail-only", 2, (2.0, 4.0, -5.0, 0.5), 1.5, "node-3"),
        FocusCase("head-second", 0, (4.2, -2.0, 0.0, -0.5), 0.5, "node-1"),
        FocusCase("confident-wrong", 1, (-5.0, 1.0, 6.2, 0.0), 1.0, "node-4"),
    )
    config = FocusConfig()
    engine = FocalTrainingEngine(config)

    reference = centralized_reference(cases, class_count, config)
    full = engine.evaluate(cases, class_count)
    chunks = engine.evaluate_chunks(cases, class_count, [2, 1, 1])

    print(f"reference objective : {reference.objective:.12f}")
    print(f"full engine         : {full.objective:.12f}")
    print(f"chunked engine      : {chunks.objective:.12f}")
    print(f"unique cases        : {full.unique_cases}")
    print(f"duplicate cases     : {full.duplicate_cases}")
    print("empty class status  :", [(stat.class_id, stat.empty) for stat in full.class_stats])
    print("class objectives    :", [round(value, 9) for value in full.class_objectives])


if __name__ == "__main__":
    main()
