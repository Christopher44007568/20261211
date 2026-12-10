"""In-place gradient noise injection with homoscedastic/heteroscedastic scales.

The injector never shrinks or zeroes the configured noise scale and never
skips a gradient entry. In particular an all-zero gradient still receives the
full additive noise draw, which is required because skipping zero gradients
would both diverge from the reproducible stream and bias optimization.

Draws are consumed in fixed chunks so the auxiliary random material never
exceeds ``chunk_size`` floats regardless of the parameter count.
"""

from __future__ import annotations
from collections.abc import Callable, Sequence

from .prng import GaussianStream


class HeteroscedasticScale:
    """Per-coordinate noise scale wrapper.

    Every entry must be a non-negative finite float. A zero entry is allowed
    for coordinates that are intrinsically non-noisy, but the injector still
    consumes a stream draw there, preserving counter alignment for all later
    coordinates and across restarts.
    """

    __slots__ = ("values",)

    def __init__(self, values: Sequence[float]) -> None:
        cleaned = [float(v) for v in values]
        for value in cleaned:
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError("noise scales must be finite")
            if value < 0.0:
                raise ValueError("noise scales must be non-negative")
        self.values = cleaned

    def __len__(self) -> int:
        return len(self.values)


Scale = float | HeteroscedasticScale

# A coordinate-addressed scale provider enables heteroscedastic noise without
# materializing a full parameter-sized scale vector.
CoordinateScale = Callable[[int], float]


class NoiseInjector:
    """Add deterministic Gaussian noise to gradient vectors in place.

    Parameters
    ----------
    stream:
        A counter-addressed :class:`GaussianStream`.
    scale:
        Either a constant homoscedastic standard deviation or a
        :class:`HeteroscedasticScale` of length equal to the gradient.
    chunk_size:
        Maximum number of Gaussian draws applied per inner loop. It does not
        allocate a second buffer: draws come from the stream's single block,
        so auxiliary random memory stays at one block per worker.
    """

    def __init__(
        self,
        stream: GaussianStream,
        scale: Scale,
        chunk_size: int = 512,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if isinstance(scale, HeteroscedasticScale) and len(scale.values) == 0:
            raise ValueError("heteroscedastic scale cannot be empty")
        if isinstance(scale, (int, float)) and float(scale) < 0.0:
            raise ValueError("noise scale must be non-negative")
        self.stream = stream
        if callable(scale):
            self.scale = scale
            self._mode = "callable"
        elif isinstance(scale, HeteroscedasticScale):
            self.scale = scale
            self._mode = "vector"
        else:
            self.scale = float(scale)
            self._mode = "constant"
        self.chunk_size = min(int(chunk_size), stream.block_size)

    def inject(self, gradient: list[float]) -> list[float]:
        """Add ``scale * N(0, 1)`` to every coordinate, in place.

        The same mutable list is returned for convenience. Every coordinate
        consumes exactly one draw, including zero-gradient coordinates and
        coordinates whose heteroscedastic scale is zero.
        """
        dimension = len(gradient)
        if self._mode == "vector":
            if len(self.scale) != dimension:
                raise ValueError(
                    "heteroscedastic scale length %d does not match gradient "
                    "length %d" % (len(self.scale), dimension)
                )

        take = self.stream.take
        chunk = self.chunk_size
        start = 0
        while start < dimension:
            end = min(start + chunk, dimension)
            draws = take(end - start)
            if self._mode == "vector":
                scales = self.scale.values
                window = scales[start:end]
                gradient[start:end] = [
                    value + sigma * draw
                    for value, sigma, draw in zip(
                        gradient[start:end], window, draws
                    )
                ]
            elif self._mode == "callable":
                scale_fn = self.scale
                window = [
                    float(scale_fn(index)) for index in range(start, end)
                ]
                for sigma in window:
                    if sigma < 0.0:
                        raise ValueError("noise scales must be non-negative")
                gradient[start:end] = [
                    value + sigma * draw
                    for value, sigma, draw in zip(
                        gradient[start:end], window, draws
                    )
                ]
            else:
                sigma = self.scale
                gradient[start:end] = [
                    value + sigma * draw
                    for value, draw in zip(gradient[start:end], draws)
                ]
            start = end
        return gradient

    @property
    def counter(self) -> int:
        return self.stream.counter

    def scale_at(self, coordinate: int) -> float:
        """Return the configured standard deviation at one coordinate."""
        if self._mode == "constant":
            return self.scale
        if self._mode == "vector":
            return self.scale.values[coordinate]
        sigma = float(self.scale(coordinate))
        if sigma < 0.0:
            raise ValueError("noise scales must be non-negative")
        return sigma

    def state(self) -> dict[str, int]:
        return self.stream.state()
