"""Independent Python reference for the UBBP stream contract.

This model is intentionally separate from the C state machine. It operates on
decoded Python code points and mirrors the documented strict stack semantics.
"""

from __future__ import annotations

import importlib.util
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def load_bracket_pairs() -> list[tuple[int, int, int, str]]:
    generator_path = ROOT / "tools" / "generate_tables.py"
    spec = importlib.util.spec_from_file_location("ubbp_generate_tables", generator_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return list(module.BRACKET_PAIRS)


BRACKET_PAIRS = load_bracket_pairs()
OPEN_BRACKETS = {opening: (kind, closing) for opening, closing, kind, _ in BRACKET_PAIRS}
CLOSE_BRACKETS = {closing: (kind, opening) for opening, closing, kind, _ in BRACKET_PAIRS}

CONTROL_INFO: dict[int, tuple[str, str]] = {
    0x202A: ("push_format", "ltr"),
    0x202B: ("push_format", "rtl"),
    0x202D: ("push_format", "ltr"),
    0x202E: ("push_format", "rtl"),
    0x2066: ("push_isolate", "ltr"),
    0x2067: ("push_isolate", "rtl"),
    0x2068: ("push_isolate", "auto"),
    0x202C: ("pop_format", None),
    0x2069: ("pop_isolate", None),
}


def strong_direction(code_point: int) -> str | None:
    bidi = unicodedata.bidirectional(chr(code_point))
    if bidi == "L":
        return "ltr"
    if bidi in ("R", "AL"):
        return "rtl"
    return None


@dataclass
class ReferenceResult:
    pairs: list[tuple[int, int, int]]
    orphans: list[dict[str, Any]]
    controls: list[dict[str, Any]]
    resolutions: list[tuple[int, str, int, int]]
    diagnostics: list[tuple[str, int, int]]


def parse_text(text: str) -> ReferenceResult:
    pairs: list[tuple[int, int, int]] = []
    orphans: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    resolutions: list[tuple[int, str, int, int]] = []
    diagnostics: list[tuple[str, int, int]] = []

    bracket_stack: list[tuple[int, int]] = []
    control_stack: list[dict[str, Any]] = []
    next_control_id = 1
    pending_fsi = 0

    def current_direction() -> str:
        if not control_stack:
            return "ltr"
        return str(control_stack[-1]["direction"])

    for offset, char in enumerate(text):
        code_point = ord(char)
        control = CONTROL_INFO.get(code_point)
        if control is not None:
            kind, requested_direction = control
            if kind.startswith("push"):
                before = current_direction()
                control_id = next_control_id
                next_control_id += 1
                category = 1 if kind == "push_format" else 2
                frame = {
                    "id": control_id,
                    "codepoint": code_point,
                    "category": category,
                    "direction": requested_direction,
                    "before": before,
                    "offset": offset,
                }
                control_stack.append(frame)
                if code_point == 0x2068:
                    pending_fsi += 1
                controls.append(
                    {
                        "id": control_id,
                        "related_id": 0,
                        "codepoint": code_point,
                        "role": 1,
                        "direction_before": before,
                        "direction_after": requested_direction,
                        "offset": offset,
                        "depth": len(control_stack),
                    }
                )
            else:
                expected_category = 1 if code_point == 0x202C else 2
                active_direction = current_direction()
                if control_stack and control_stack[-1]["category"] == expected_category:
                    closed = control_stack.pop()
                    control_id = next_control_id
                    next_control_id += 1
                    controls.append(
                        {
                            "id": control_id,
                            "related_id": closed["id"],
                            "codepoint": code_point,
                            "role": 2,
                            "direction_before": closed["direction"],
                            "direction_after": closed["before"],
                            "offset": offset,
                            "depth": len(control_stack),
                        }
                    )
                else:
                    reason = (
                        "unmatched_pdf"
                        if code_point == 0x202C
                        else "unmatched_pdi"
                    )
                    diagnostics.append((reason, offset, code_point))
                    control_id = next_control_id
                    next_control_id += 1
                    controls.append(
                        {
                            "id": control_id,
                            "related_id": 0,
                            "codepoint": code_point,
                            "role": 2,
                            "reason": reason,
                            "direction_before": active_direction,
                            "direction_after": active_direction,
                            "offset": offset,
                            "depth": len(control_stack),
                        }
                    )
            continue

        if pending_fsi:
            direction = strong_direction(code_point)
            if direction is not None:
                for frame in reversed(control_stack):
                    if (
                        frame["category"] == 2
                        and frame["codepoint"] == 0x2068
                        and frame["direction"] == "auto"
                    ):
                        frame["direction"] = direction
                        pending_fsi -= 1
                        resolutions.append((frame["id"], direction, offset, code_point))
                        break

        if code_point in OPEN_BRACKETS:
            kind, _closing = OPEN_BRACKETS[code_point]
            bracket_stack.append((kind, offset))
        elif code_point in CLOSE_BRACKETS:
            kind, _opening = CLOSE_BRACKETS[code_point]
            if not bracket_stack:
                orphans.append(
                    {
                        "kind": kind,
                        "role": "close",
                        "reason": "unmatched_closing_bracket",
                        "offset": offset,
                        "expected_kind": None,
                    }
                )
                diagnostics.append(("unmatched_closing_bracket", offset, code_point))
            elif bracket_stack[-1][0] != kind:
                expected_kind = bracket_stack[-1][0]
                orphans.append(
                    {
                        "kind": kind,
                        "role": "close",
                        "reason": "mismatched_bracket",
                        "offset": offset,
                        "expected_kind": expected_kind,
                    }
                )
                diagnostics.append(("mismatched_bracket", offset, code_point))
            else:
                open_kind, open_offset = bracket_stack.pop()
                assert open_kind == kind
                pairs.append((kind, open_offset, offset))

    for kind, offset in bracket_stack:
        orphans.append(
            {
                "kind": kind,
                "role": "open",
                "reason": "unclosed_bracket",
                "offset": offset,
                "expected_kind": None,
            }
        )
        diagnostics.append(("unclosed_bracket", offset, 0))

    for frame in control_stack:
        diagnostics.append(
            ("unclosed_direction_control", frame["offset"], frame["codepoint"])
        )

    pairs.sort(key=lambda item: item[1])
    return ReferenceResult(pairs, orphans, controls, resolutions, diagnostics)


def actual_report_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "pairs": [
            (pair["kind"], pair["open"]["offset"], pair["close"]["offset"])
            for pair in report["pairs"]
        ],
        "orphans": [
            (
                orphan["kind"],
                orphan["role"],
                orphan["reason"],
                orphan["offset"],
                orphan["expected_kind"],
            )
            for orphan in report["orphans"]
        ],
        "controls": [
            (
                control["codepoint"],
                1 if control["role"] == "push" else 2,
                control["direction_before"],
                control["direction_after"],
                control["offset"],
            )
            for control in report["controls"]
        ],
        "resolutions": [
            (
                resolution["control_id"],
                resolution["direction"],
                resolution["offset"],
                resolution["strong_codepoint"],
            )
            for resolution in report["fsi_resolutions"]
        ],
        "diagnostics": [
            (diagnostic["code"], diagnostic["offset"], diagnostic["codepoint"])
            for diagnostic in report["diagnostics"]
        ],
    }


def assert_matches_reference(text: str, report: dict[str, Any]) -> None:
    expected = parse_text(text)
    actual = actual_report_summary(report)
    assert actual["pairs"] == expected.pairs, (actual["pairs"], expected.pairs)

    expected_orphans = [
        (
            orphan["kind"],
            orphan["role"],
            orphan["reason"],
            orphan["offset"],
            orphan["expected_kind"],
        )
        for orphan in expected.orphans
    ]
    assert actual["orphans"] == expected_orphans, (
        actual["orphans"],
        expected_orphans,
    )

    expected_controls = [
        (
            control["codepoint"],
            control["role"],
            control["direction_before"],
            control["direction_after"],
            control["offset"],
        )
        for control in expected.controls
    ]
    assert actual["controls"] == expected_controls, (
        actual["controls"],
        expected_controls,
    )

    assert actual["resolutions"] == expected.resolutions, (
        actual["resolutions"],
        expected.resolutions,
    )
    assert actual["diagnostics"] == expected.diagnostics, (
        actual["diagnostics"],
        expected.diagnostics,
    )
