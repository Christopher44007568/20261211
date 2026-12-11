"""Independent whole-machine reference using exact float64 summation."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass
from typing import Sequence

from .model import AffineParameters, BatchResult, FamilyStats, GroupPlan


def as_float_array(values: Sequence[float] | array[float] | None, length: int) -> array[float]:
    if values is None:
        return array("d", [0.0]) * length
    result = array("d", values)
    if len(result) != length:
        raise ValueError(f"expected {length} float values, got {len(result)}")
    return result


def identity_affine(channels: int) -> AffineParameters:
    return AffineParameters(array("d", [1.0]) * channels, array("d", [0.0]) * channels)


@dataclass
class ReferenceResult:
    output: array[float]
    family_stats: dict[tuple[int, str | int], FamilyStats]
    gamma_grad: array[float] | None
    beta_grad: array[float] | None


def _index(sample: int, channel: int, spatial: int, channels: int, spatial_count: int) -> int:
    return ((sample * channels + channel) * spatial_count + spatial)


def whole_machine_reference(
    x: Sequence[float],
    plan: GroupPlan,
    sample_count: int,
    spatial_count: int,
    affine: AffineParameters | None = None,
    dout: Sequence[float] | None = None,
) -> ReferenceResult:
    """Compute the complete batch as one machine, with no node reduction.

    The reference uses ``math.fsum`` for family sums and squared deviations.
    It deliberately has no knowledge of shard boundaries or node order.
    """

    channels = plan.channels
    expected_length = sample_count * channels * spatial_count
    x_values = array("d", x)
    if len(x_values) != expected_length:
        raise ValueError(f"activation length {len(x_values)} != {expected_length}")

    if affine is None:
        affine = identity_affine(channels)
    gamma = affine.gamma
    beta = affine.beta

    upstream = array("d", dout) if dout is not None else None
    if upstream is not None and len(upstream) != expected_length:
        raise ValueError(f"upstream length {len(upstream)} != {expected_length}")

    output = array("d", [0.0]) * expected_length
    gamma_grad = array("d", [0.0]) * channels if upstream is not None else None
    beta_grad = array("d", [0.0]) * channels if upstream is not None else None
    stats: dict[tuple[int, str | int], FamilyStats] = {}

    for sample in range(sample_count):
        for group in plan.groups:
            key = (sample, group.group_id)
            element_count = group.size * spatial_count
            if element_count == 0:
                stats[key] = FamilyStats(sample_id=sample, group_id=group.group_id)
                continue

            def values() -> float:
                for channel in range(group.start, group.end):
                    base = (sample * channels + channel) * spatial_count
                    for spatial in range(spatial_count):
                        yield x_values[base + spatial]

            total = math.fsum(values())
            mean = total / element_count
            squared_deviations = math.fsum(
                (value - mean) ** 2 for value in values()
            )
            variance = max(0.0, squared_deviations / element_count)
            inv_std = 1.0 / math.sqrt(variance + plan.eps)
            stats[key] = FamilyStats(
                sample_id=sample,
                group_id=group.group_id,
                count=element_count,
                mean=mean,
                m2=squared_deviations,
            )

            for channel in range(group.start, group.end):
                gamma_value = gamma[channel]
                beta_value = beta[channel]
                base = (sample * channels + channel) * spatial_count
                for spatial in range(spatial_count):
                    index = base + spatial
                    normalized = (x_values[index] - mean) * inv_std
                    output[index] = gamma_value * normalized + beta_value
                    if upstream is not None and gamma_grad is not None and beta_grad is not None:
                        upstream_value = upstream[index]
                        gamma_grad[channel] += upstream_value * normalized
                        beta_grad[channel] += upstream_value

    return ReferenceResult(output=output, family_stats=stats, gamma_grad=gamma_grad, beta_grad=beta_grad)


def compare_batch_result(actual: BatchResult, expected: ReferenceResult, tolerance: float = 1e-10) -> list[str]:
    """Return a list of mismatch descriptions; empty means parity."""

    errors: list[str] = []
    if actual.output is not None:
        worst = 0.0
        for index, (actual_value, expected_value) in enumerate(zip(actual.output, expected.output, strict=True)):
            scale = max(abs(expected_value), 1e-12)
            worst = max(worst, abs(actual_value - expected_value) / scale)
        if worst > tolerance:
            errors.append(f"output relative error {worst:.3e} exceeds {tolerance:.0e}")

    if set(actual.family_stats) != set(expected.family_stats):
        errors.append(
            f"family identity sets differ: actual={sorted(map(str, actual.family_stats))} "
            f"expected={sorted(map(str, expected.family_stats))}"
        )
    for key, expected_stats in expected.family_stats.items():
        actual_stats = actual.family_stats.get(key)
        if actual_stats is None:
            errors.append(f"missing family identity {key}")
            continue
        if actual_stats.count != expected_stats.count:
            errors.append(f"{key}: count {actual_stats.count} != {expected_stats.count}")
        if expected_stats.count:
            mean_scale = max(abs(expected_stats.mean), 1e-12)
            mean_error = abs(actual_stats.mean - expected_stats.mean) / mean_scale
            if mean_error > tolerance:
                errors.append(f"{key}: mean relative error {mean_error:.3e}")
            var_error = abs(actual_stats.variance - expected_stats.variance) / max(
                expected_stats.variance, 1e-12
            )
            if var_error > tolerance * 100:
                errors.append(f"{key}: variance relative error {var_error:.3e}")

    if expected.gamma_grad is not None and actual.gamma_grad is not None:
        from .model import relative_element_error

        error = relative_element_error(actual.gamma_grad, expected.gamma_grad)
        if error > tolerance:
            errors.append(f"gamma_grad relative error {error:.3e}")
    if expected.beta_grad is not None and actual.beta_grad is not None:
        from .model import relative_element_error

        error = relative_element_error(actual.beta_grad, expected.beta_grad)
        if error > tolerance:
            errors.append(f"beta_grad relative error {error:.3e}")
    return errors
