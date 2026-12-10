"""Quick start for the competing-risk CIF accumulator."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competing_risks import CompetingRiskAccumulator


def main() -> None:
    accumulator = CompetingRiskAccumulator()
    accumulator.update(
        [
            (1, "cause_cardiovascular"),
            (1, "cause_cancer"),
            (1, 0),  # type 0 is the default censoring code
            (2, "cause_cancer"),
            (2, "cause_cardiovascular"),
            (3, 0),
            (4, "cause_cardiovascular"),
        ]
    )

    report = accumulator.result()
    print("event types:", report.event_types)
    print("times:", report.times)
    for cause in report.event_types:
        curve = report.curve(cause)
        print(cause, curve.times, [round(value, 6) for value in curve.values])
    print("overall risk:", [round(value, 6) for value in report.overall_risk])
    print("conservation:", report.conservation)
    print("curve(0):", report.curve(0).status)


if __name__ == "__main__":
    main()
