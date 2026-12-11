"""Deterministic fixtures shared by DCGN tests."""

from __future__ import annotations

import random
from array import array

from dcgn.model import AffineParameters, GroupPlan


def make_activation(seed: int, sample_count: int, channels: int, spatial_count: int, with_dout: bool = True):
    rng = random.Random(seed)
    length = sample_count * channels * spatial_count
    x = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    dout = array("d", (rng.gauss(0.0, 1.0) for _ in range(length))) if with_dout else None
    gamma = array("d", [1.0 + 0.07 * rng.random() for _ in range(channels)])
    beta = array("d", [0.03 * rng.random() for _ in range(channels)])
    affine = AffineParameters(gamma, beta)
    return x, dout, affine


def assert_close_relative(testcase, actual, expected, tolerance=1e-10):
    worst = 0.0
    for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
        scale = max(abs(e), 1e-12)
        worst = max(worst, abs(a - e) / scale)
    testcase.assertLessEqual(
        worst,
        tolerance,
        msg=f"maximum relative error {worst:.3e} exceeds {tolerance:.0e}",
    )
    return worst
