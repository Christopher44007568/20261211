#!/usr/bin/env python3
"""Minimal scalar_batch usage example. Build the library with `make lib`."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import scalar_batch as sb  # noqa: E402


def main() -> None:
    # Ascending coefficients are c0 + c1*x + c2*x^2.
    ascending = [1.0, -2.0, 3.0]
    points = [-1.0, 0.0, 1.0, 2.0]
    print("ascending:", list(sb.evaluate_polynomial(ascending, points)))

    # The same polynomial in reverse coefficient order is [c2, c1, c0].
    descending = [3.0, -2.0, 1.0]
    print("descending:", list(
        sb.evaluate_polynomial(descending, points, order="descending")))

    # P(x) = (2 + 3*x^2) + x*(4 + 5*x^2).
    print("even/odd:", list(sb.evaluate_even_odd(
        [2.0, 3.0], [4.0, 5.0], [2.0])))


if __name__ == "__main__":
    main()
