"""End-to-end acceptance checks aligned with the requested metric contract."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from group_equal_opportunity import GroupEqualOpportunity, InvalidLabelError, MissingGroupError


def reference_report(records):
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for group, actual, prediction in records:
        cells[group][(actual << 1) | prediction] += 1

    tpr_values = []
    fpr_values = []
    groups = {}
    for group, cell in cells.items():
        tn, fp, fn, tp = cell
        tpr = None if tp + fn == 0 else tp / (tp + fn)
        fpr = None if fp + tn == 0 else fp / (fp + tn)
        if tpr is not None:
            tpr_values.append(tpr)
        if fpr is not None:
            fpr_values.append(fpr)
        groups[group] = {"tpr": tpr, "fpr": fpr, "cell": cell}

    tpr_gap = None if len(tpr_values) < 2 else max(tpr_values) - min(tpr_values)
    fpr_gap = None if len(fpr_values) < 2 else max(fpr_values) - min(fpr_values)
    defined_gaps = [gap for gap in (tpr_gap, fpr_gap) if gap is not None]
    max_gap = None if not defined_gaps else max(defined_gaps)
    return {"groups": groups, "tpr_gap": tpr_gap, "fpr_gap": fpr_gap, "max_gap": max_gap}


def main() -> int:
    rng = random.Random(20261211)
    records = [
        (rng.choice(("A", "B", "C", "D")), rng.randrange(2), rng.randrange(2))
        for _ in range(10_000)
    ]
    records.extend([
        ("zero-positive", 0, 0),
        ("zero-positive", 0, 1),
        ("zero-negative", 1, 0),
        ("zero-negative", 1, 1),
    ])
    shards = [records[index:index + 97] for index in range(0, len(records), 97)]
    rng.shuffle(shards)
    for shard in shards:
        rng.shuffle(shard)

    calculator = GroupEqualOpportunity()
    for shard in shards:
        calculator.update(shard)
    report = calculator.result()
    expected = reference_report(records)

    checks = []

    def close_or_both_none(actual, expected):
        return actual is expected if expected is None else math.isclose(actual, expected, abs_tol=1e-10)

    for group_report in report["groups"]:
        group = group_report["group"]
        expected_group = expected["groups"][group]
        checks.extend([
            (f"{group}:counts", group_report["counts"] == dict(zip(
                ("true_negative", "false_positive", "false_negative", "true_positive"),
                expected_group["cell"],
            ))),
            (f"{group}:tpr", close_or_both_none(group_report["true_positive_rate"], expected_group["tpr"])),
            (f"{group}:fpr", close_or_both_none(group_report["false_positive_rate"], expected_group["fpr"])),
        ])

    checks.extend([
        ("tpr_gap", close_or_both_none(report["tpr_gap"], expected["tpr_gap"])),
        ("fpr_gap", close_or_both_none(report["fpr_gap"], expected["fpr_gap"])),
        (
            "empty_denominator_rate_is_null",
            any(group["false_positive_rate"] is None for group in report["groups"])
            and any(group["true_positive_rate"] is None for group in report["groups"]),
        ),
        ("no_default_groups", report["group_count"] == len(expected["groups"])),
    ])

    try:
        GroupEqualOpportunity().update([(None, 1, 1)])
        checks.append(("missing_group_rejected", False))
    except MissingGroupError:
        checks.append(("missing_group_rejected", True))

    try:
        GroupEqualOpportunity().update([("A", 1, 1, 3)])
        checks.append(("duplicate_weight_rejected", False))
    except InvalidLabelError:
        checks.append(("duplicate_weight_rejected", True))

    result = {
        "all_ok": all(passed for _, passed in checks),
        "checks": [{"name": name, "passed": passed} for name, passed in checks],
        "record_count": report["record_count"],
        "group_count": report["group_count"],
    }
    output = Path("artifacts/acceptance-report.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
