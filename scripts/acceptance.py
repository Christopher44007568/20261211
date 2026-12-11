#!/usr/bin/env python3
"""Deterministic high-precision acceptance checks for scalar_batch."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from array import array

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import scalar_batch as sb  # noqa: E402


TOLERANCE = 1e-10


class AcceptanceReport:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[str] = []
        self.case_count = 0
        self.max_error = 0.0
        self.max_error_case = ""
        self.started = time.perf_counter()

    def check(self, condition: bool, description: str) -> None:
        self.checks += 1
        if not condition:
            self.failures.append(description)

    def observe_error(self, error: float, case_name: str) -> None:
        if math.isfinite(error) and error > self.max_error:
            self.max_error = error
            self.max_error_case = case_name

    def write(self, path: Path, passed: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "uid": "5-0059",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "threshold_absolute": TOLERANCE,
            "passed": passed,
            "cases": self.case_count,
            "checks": self.checks,
            "failures": self.failures,
            "max_absolute_error": self.max_error,
            "max_error_case": self.max_error_case,
            "elapsed_seconds": time.perf_counter() - self.started,
            "python": sys.version.split()[0],
            "platform": sys.platform,
        }
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")


def ensure_library() -> Path:
    library = ROOT / "build" / "libscalar_batch.so"
    if not library.exists():
        result = subprocess.run(
            ["make", "-C", str(ROOT), "lib"],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Failed to build scalar_batch library:\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
    return library


def exact_polynomial_value(coefficients: list[float],
                           point: float,
                           order: str) -> Fraction:
    if order == "ascending":
        ascending = list(coefficients)
    else:
        ascending = list(reversed(coefficients))

    value = Fraction(0)
    x = Fraction(point)
    for coefficient in reversed(ascending):
        value = value * x + Fraction(coefficient)
    return value


def compare_finite_case(report: AcceptanceReport,
                        native: sb.ctypes.CDLL,
                        case_name: str,
                        coefficients: list[float],
                        points: list[float],
                        order: str = "ascending",
                        tolerance: float = TOLERANCE) -> None:
    report.case_count += 1
    outputs = sb.evaluate_polynomial(
        coefficients, points, order=order, native_library=native
    )
    report.check(len(outputs) == len(points),
                 f"{case_name}: output length {len(outputs)} != {len(points)}")

    worst = 0.0
    for index, (output, point) in enumerate(zip(outputs, points)):
        expected = exact_polynomial_value(coefficients, point, order)
        error_fraction = abs(Fraction(float(output)) - expected)
        error = float(error_fraction)
        worst = max(worst, error)
        report.observe_error(error, f"{case_name}[{index}]")
        report.check(
            error < tolerance,
            f"{case_name}[{index}] x={point!r} order={order} "
            f"output={output!r} exact={float(expected)!r} error={error:.3e}",
        )
    report.check(worst <= tolerance,
                 f"{case_name}: worst error {worst:.3e} exceeds {tolerance:.0e}")


def check_buffer_read_only(report: AcceptanceReport,
                            native: sb.ctypes.CDLL,
                            coefficients: list[float],
                            points: list[float],
                            order: str) -> None:
    coeff_buffer = array("d", coefficients)
    point_buffer = array("d", points)
    coeff_before = bytes(coeff_buffer)
    point_before = bytes(point_buffer)

    sb.evaluate_polynomial(
        coeff_buffer, point_buffer, order=order, native_library=native
    )
    report.check(bytes(coeff_buffer) == coeff_before,
                 "coefficient buffer bytes changed during evaluation")
    report.check(bytes(point_buffer) == point_before,
                 "point buffer bytes changed during evaluation")


def test_fixed_and_order_cases(report: AcceptanceReport,
                               native: sb.ctypes.CDLL) -> None:
    compare_finite_case(
        report, native, "fixed-quadratic",
        [1.0, -2.0, 3.0],
        [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0],
        "ascending",
    )
    compare_finite_case(
        report, native, "fixed-reverse-quadratic",
        [3.0, -2.0, 1.0],
        [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0],
        "descending",
    )

    highest_asc = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0]
    highest_desc = list(reversed(highest_asc))
    points = [0.0, 1.0, -1.0, 2.0, -2.0, 0.5]
    compare_finite_case(report, native, "highest-term-ascending",
                        highest_asc, points, "ascending")
    compare_finite_case(report, native, "highest-term-descending",
                        highest_desc, points, "descending")


def test_random_degrees_and_tails(report: AcceptanceReport,
                                  native: sb.ctypes.CDLL) -> None:
    rng = random.Random(50059)
    degrees = [0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 16, 21, 24, 32, 48, 64]
    tail_lengths = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33,
                    63, 64, 65, 127, 128, 129, 257]

    for degree in degrees:
        scale = 0.2 if degree <= 16 else 0.03
        coefficients = [rng.uniform(-scale, scale) for _ in range(degree + 1)]
        count = tail_lengths[degree % len(tail_lengths)]
        points = [rng.uniform(-1.0, 1.0) for _ in range(count)]
        points[:5] = [-1.0, 0.0, 1.0, 0.5, -0.5][: min(5, count)]

        compare_finite_case(report, native, f"random-d{degree}-asc",
                            coefficients, points, "ascending")
        compare_finite_case(report, native, f"random-d{degree}-desc",
                            list(reversed(coefficients)), points,
                            "descending")
        check_buffer_read_only(report, native, coefficients, points,
                               "ascending")

        if degree <= 8:
            wide_points = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
            wide_coefficients = [rng.uniform(-0.01, 0.01)
                                 for _ in range(degree + 1)]
            compare_finite_case(report, native, f"wide-d{degree}",
                                wide_coefficients, wide_points, "ascending")

    # Exhaust the important SIMD and scalar tail lengths for one degree.
    tail_coefficients = [0.12 * math.sin(1.7 * i + 0.4) for i in range(17)]
    for count in list(range(0, 133)) + [255, 256, 257, 1000]:
        points = [
            math.sin(i * 12.9898 + count * 0.17) * 0.9
            for i in range(count)
        ]
        if count:
            points[0] = 0.0
            points[-1] = 1.0
        compare_finite_case(report, native, f"tail-n{count}",
                            tail_coefficients, points, "ascending")


def test_even_odd_segments(report: AcceptanceReport,
                           native: sb.ctypes.CDLL) -> None:
    rng = random.Random(590059)
    for degree in range(0, 33):
        even_count = degree // 2 + 1
        odd_count = (degree + 1) // 2
        even = [rng.uniform(-0.2, 0.2) for _ in range(even_count)]
        odd = [rng.uniform(-0.2, 0.2) for _ in range(odd_count)]
        points = [rng.uniform(-1.2, 1.2) for _ in range((degree % 9) + 1)]
        points[:3] = [-1.0, 0.0, 1.0][: min(3, len(points))]

        outputs, status = sb.evaluate_even_odd(
            even, odd, points, return_status=True, native_library=native
        )
        report.check(all(flag == sb.POINT_OK for flag in status),
                     f"even-odd d{degree}: unexpected status {status}")

        interleaved = [0.0] * (degree + 1)
        for j, value in enumerate(even):
            interleaved[2 * j] = value
        for j, value in enumerate(odd):
            interleaved[2 * j + 1] = value

        for i, point in enumerate(points):
            expected = exact_polynomial_value(interleaved, point, "ascending")
            error = float(abs(Fraction(float(outputs[i])) - expected))
            report.observe_error(error, f"even-odd-d{degree}[{i}]")
            report.check(error < TOLERANCE,
                         f"even-odd d{degree} point {i} error {error:.3e}")

    # The two segment identities must produce distinguishable, correct results.
    even = [2.0, 3.0]
    odd = [4.0, 5.0]
    points = [2.0]
    correct = sb.evaluate_even_odd(even, odd, points,
                                    native_library=native)[0]
    swapped = sb.evaluate_even_odd(odd, even, points,
                                    native_library=native)[0]
    report.check(abs(correct - 62.0) < 1e-12,
                 f"even/odd identity expected 62 got {correct}")
    report.check(abs(swapped - 52.0) < 1e-12,
                 f"swapped even/odd expected 52 got {swapped}")
    report.check(correct != swapped,
                 "even and odd segment identities collapsed")


def test_empty_and_repeated(report: AcceptanceReport,
                            native: sb.ctypes.CDLL) -> None:
    empty_points = sb.evaluate_polynomial(
        [1.0, 2.0], [], native_library=native
    )
    report.check(len(empty_points) == 0, "empty point list did not return empty")

    zero_poly = sb.evaluate_polynomial(
        [], [1.0, 2.0, 3.0], native_library=native
    )
    report.check(list(zero_poly) == [0.0, 0.0, 0.0],
                 "empty coefficient list did not yield zero polynomial")

    coefficients = [0.1 * math.sin(i * 0.71) for i in range(17)]
    points = [math.sin(i * 2.17) for i in range(5000)]
    first = sb.evaluate_polynomial(
        coefficients, points, native_library=native
    )
    first_bytes = bytes(first)
    for call in range(20):
        current = sb.evaluate_polynomial(
            coefficients, points, native_library=native
        )
        report.check(bytes(current) == first_bytes,
                     f"repeated call {call} drifted from first result")

    compare_finite_case(report, native, "large-repeated-reference",
                        coefficients, points, "ascending")


def test_non_finite(report: AcceptanceReport,
                    native: sb.ctypes.CDLL) -> None:
    nan = math.nan
    inf = math.inf
    coefficients = [1.0, 2.0, 3.0]
    points = [nan, inf, -inf, 0.0, 1.0, -1.0]
    outputs, status = sb.evaluate_polynomial(
        coefficients, points, return_status=True, native_library=native
    )

    report.check(math.isnan(outputs[0]), "NaN point did not produce NaN")
    report.check(bool(status[0] & sb.POINT_NON_FINITE_POINT),
                 "NaN point missing status bit")
    report.check(math.isinf(outputs[1]) and outputs[1] > 0,
                 "+infinity polynomial sign/value wrong")
    report.check(math.isinf(outputs[2]) and outputs[2] > 0,
                 "-infinity even-degree sign wrong")
    report.check(outputs[3] == 1.0 and outputs[4] == 6.0 and outputs[5] == 2.0,
                 "finite non-finite-case points were miscomputed")

    trailing_asc = [1.0, 2.0, 3.0, 0.0]
    trailing_desc = [0.0, 3.0, 2.0, 1.0]
    inf_points = [inf, -inf]
    asc = sb.evaluate_polynomial(
        trailing_asc, inf_points, native_library=native
    )
    desc = sb.evaluate_polynomial(
        trailing_desc, inf_points, order="descending", native_library=native
    )
    report.check(all(math.isinf(v) and v > 0 for v in asc),
                 "ascending trailing-zero highest nonzero term mishandled")
    report.check(all(math.isinf(v) and v > 0 for v in desc),
                 "descending trailing-zero highest nonzero term mishandled")

    nan_coeff_outputs, nan_status = sb.evaluate_polynomial(
        [1.0, nan, 3.0], [0.0, 1.0], return_status=True,
        native_library=native,
    )
    report.check(all(math.isnan(v) for v in nan_coeff_outputs),
                 "NaN coefficient did not propagate")
    report.check(all(flag & sb.POINT_NON_FINITE_COEFFICIENT
                     for flag in nan_status),
                 "NaN coefficient status missing")

    inf_coeff = [1.0, inf, 3.0]
    first = sb.evaluate_polynomial(inf_coeff, [0.0, 1.0],
                                   native_library=native)
    second = sb.evaluate_polynomial(inf_coeff, [0.0, 1.0],
                                    native_library=native)
    report.check(bytes(first) == bytes(second),
                 "infinite-coefficient calls were not deterministic")


def main() -> int:
    library_path = ensure_library()
    native = sb.load_library(library_path)

    report = AcceptanceReport()
    test_fixed_and_order_cases(report, native)
    test_random_degrees_and_tails(report, native)
    test_even_odd_segments(report, native)
    test_empty_and_repeated(report, native)
    test_non_finite(report, native)

    passed = not report.failures and report.max_error < TOLERANCE
    report.write(ROOT / "reports" / "acceptance-report.json", passed)

    print(f"acceptance cases={report.case_count} checks={report.checks} "
          f"max_abs_error={report.max_error:.3e} threshold={TOLERANCE:.0e}")
    if report.max_error_case:
        print(f"max error location: {report.max_error_case}")
    if report.failures:
        print(f"FAILURES ({len(report.failures)}):")
        for failure in report.failures[:40]:
            print(" -", failure)
        return 1
    print("ACCEPTANCE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
