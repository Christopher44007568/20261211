"""Pure-Python fallback kernel with the same contract as the native kernel."""

from __future__ import annotations

import math
from array import array

from .errors import KernelError


class PurePythonKernel:
    version_name = "dcgn-pure-python-1.0"

    def version(self) -> str:
        return self.version_name

    def local_welford(
        self,
        x: array,
        sample_count: int,
        channels: int,
        spatial_count: int,
        group_starts: array,
        group_ends: array,
        counts: array,
        means: array,
        m2: array,
        threads: int = 1,
    ) -> None:
        del threads
        group_count = len(group_starts)
        for index in range(sample_count * group_count):
            counts[index] = 0
            means[index] = 0.0
            m2[index] = 0.0

        for sample in range(sample_count):
            for group in range(group_count):
                count = 0
                mean = 0.0
                m2_value = 0.0
                for channel in range(group_starts[group], group_ends[group]):
                    base = (sample * channels + channel) * spatial_count
                    for spatial in range(spatial_count):
                        value = x[base + spatial]
                        count += 1
                        delta = value - mean
                        mean += delta / count
                        delta2 = value - mean
                        m2_value += delta * delta2
                index = sample * group_count + group
                counts[index] = count
                means[index] = mean
                m2[index] = m2_value

    def apply_affine(
        self,
        x: array,
        dout: array | None,
        y: array,
        sample_count: int,
        channels: int,
        spatial_count: int,
        group_count: int,
        channel_group: array,
        family_mean: array,
        family_inv_std: array,
        gamma: array,
        beta: array,
        dgamma: array | None,
        dbeta: array | None,
        threads: int = 1,
    ) -> None:
        del threads
        if dgamma is not None:
            for index in range(channels):
                dgamma[index] = 0.0
        if dbeta is not None:
            for index in range(channels):
                dbeta[index] = 0.0

        for channel in range(channels):
            group = channel_group[channel]
            gamma_value = gamma[channel]
            beta_value = beta[channel]
            gamma_gradient = 0.0
            beta_gradient = 0.0
            for sample in range(sample_count):
                family_index = sample * group_count + group
                mean = family_mean[family_index]
                inv_std = family_inv_std[family_index]
                base = (sample * channels + channel) * spatial_count
                for spatial in range(spatial_count):
                    index = base + spatial
                    normalized = (x[index] - mean) * inv_std
                    y[index] = gamma_value * normalized + beta_value
                    if dout is not None:
                        upstream = dout[index]
                        gamma_gradient += upstream * normalized
                        beta_gradient += upstream
            if dgamma is not None:
                dgamma[channel] = gamma_gradient
            if dbeta is not None:
                dbeta[channel] = beta_gradient

    def baseline_per_group(
        self,
        x: array,
        dout: array | None,
        y: array,
        sample_count: int,
        channels: int,
        spatial_count: int,
        group_starts: array,
        group_ends: array,
        gamma: array,
        beta: array,
        dgamma: array | None,
        dbeta: array | None,
        epsilon: float,
    ) -> None:
        if dgamma is not None:
            for index in range(channels):
                dgamma[index] = 0.0
        if dbeta is not None:
            for index in range(channels):
                dbeta[index] = 0.0

        for group in range(len(group_starts)):
            for sample in range(sample_count):
                count = 0
                mean = 0.0
                m2_value = 0.0
                for channel in range(group_starts[group], group_ends[group]):
                    base = (sample * channels + channel) * spatial_count
                    for spatial in range(spatial_count):
                        value = x[base + spatial]
                        count += 1
                        delta = value - mean
                        mean += delta / count
                        delta2 = value - mean
                        m2_value += delta * delta2

                if count == 0:
                    continue
                inv_std = 1.0 / math.sqrt(m2_value / count + epsilon)
                for channel in range(group_starts[group], group_ends[group]):
                    base = (sample * channels + channel) * spatial_count
                    for spatial in range(spatial_count):
                        index = base + spatial
                        normalized = (x[index] - mean) * inv_std
                        y[index] = gamma[channel] * normalized + beta[channel]
                        if dout is not None and dgamma is not None and dbeta is not None:
                            upstream = dout[index]
                            dgamma[channel] += upstream * normalized
                            dbeta[channel] += upstream


def get_kernel(prefer: str = "auto") -> object:
    """Return the native kernel when available, otherwise the pure-Python one."""

    if prefer == "pure":
        return PurePythonKernel()
    if prefer == "native":
        from .native import NativeKernel

        return NativeKernel()
    if prefer != "auto":
        raise KernelError(f"unknown kernel preference: {prefer!r}")
    try:
        from .native import NativeKernel

        return NativeKernel()
    except Exception:
        return PurePythonKernel()
