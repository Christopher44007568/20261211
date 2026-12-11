"""Independent pure-Python Horner reference used by the benchmark gate."""

from __future__ import annotations

from array import array
from typing import Sequence, Union

from . import ORDER_ASCENDING, coefficient_order_code


def evaluate_polynomial_python(
    coefficients: Sequence[float],
    points: Sequence[float],
    order: Union[int, str] = ORDER_ASCENDING,
) -> array:
    """Straight scalar Horner path with no C/Native acceleration."""
    order_code = coefficient_order_code(order)
    coeff = [float(value) for value in coefficients]
    xs = [float(value) for value in points]
    outputs = array("d")

    if not coeff:
        return array("d", [0.0]) * len(xs)

    if order_code == ORDER_ASCENDING:
        for x in xs:
            value = coeff[-1]
            for index in range(len(coeff) - 2, -1, -1):
                value = value * x + coeff[index]
            outputs.append(value)
    else:
        for x in xs:
            value = coeff[0]
            for index in range(1, len(coeff)):
                value = value * x + coeff[index]
            outputs.append(value)

    return outputs
