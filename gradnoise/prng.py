"""Counter-based reproducible Gaussian random streams.

Each stream is addressed deterministically:

* ``stream_key(seed, stream_id)`` derives an independent 64-bit key per
  (seed, stream) pair using SplitMix64.
* Every fixed-size block inside a stream is regenerated from a block seed
  derived from ``(stream_key, block_index)``. A standard
  :class:`random.Random` instance then fills the block with standard normal
  draws via :meth:`random.Random.gauss`.

Because the value at logical index ``i`` depends only on ``(seed, stream_id,
i)`` and never on wall-clock timing or draw history, streams can be resumed
from an arbitrary counter with bit-identical values. The persisted state of a
stream is a single integer counter plus fixed configuration, i.e. O(1) and
independent of model size.
"""

from __future__ import annotations

import random

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def splitmix64(value: int) -> int:
    """Return the SplitMix64 bijection of a 64-bit integer."""
    value = (value + GOLDEN) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return value ^ (value >> 31)


def stream_key(seed: int, stream_id: int) -> int:
    """Derive an independent 64-bit key for a (seed, worker stream) pair."""
    if seed < 0 or stream_id < 0:
        raise ValueError("seed and stream_id must be non-negative integers")
    return splitmix64(
        (splitmix64(seed) + splitmix64(stream_id + GOLDEN)) & MASK64
    )


def _block_seed(key: int, block_index: int) -> int:
    return splitmix64((key + (block_index + 1) * GOLDEN) & MASK64)


class GaussianStream:
    """A reproducible standard-normal stream addressed by a monotonic counter.

    Parameters
    ----------
    seed:
        Global fixed seed.
    stream_id:
        Stable worker/stream identifier. Different ids get independent keys.
    block_size:
        Number of Gaussian draws materialized per block. Bounds the random
        state that must be kept in memory at any time.
    counter:
        Logical high-water mark to resume from. The first returned draw is
        exactly the draw this stream would have produced at that index.
    """

    def __init__(
        self,
        seed: int,
        stream_id: int,
        block_size: int = 256,
        counter: int = 0,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.seed = int(seed)
        self.stream_id = int(stream_id)
        self.block_size = int(block_size)
        self.key = stream_key(self.seed, self.stream_id)
        self._block_index = 0
        self._offset = 0
        self._buffer: list[float] = []
        self.seek(int(counter))

    def seek(self, counter: int) -> None:
        """Position the stream so the next draw is logical index ``counter``."""
        if counter < 0:
            raise ValueError("counter must be non-negative")
        self.counter = counter
        self._block_index, self._offset = divmod(counter, self.block_size)
        self._load_block()

    def _load_block(self) -> None:
        rng = random.Random(_block_seed(self.key, self._block_index))
        self._buffer = [rng.gauss(0.0, 1.0) for _ in range(self.block_size)]

    def next_gaussian(self) -> float:
        """Consume and return the next standard normal draw."""
        if self._offset >= self.block_size:
            self._block_index += 1
            self._offset = 0
            self._load_block()
        value = self._buffer[self._offset]
        self._offset += 1
        self.counter += 1
        return value

    def take(self, count: int) -> list[float]:
        """Consume and return ``count`` standard normal draws."""
        if count < 0:
            raise ValueError("count must be non-negative")
        out: list[float] = []
        remaining = count
        while remaining:
            available = self.block_size - self._offset
            take = min(available, remaining)
            out.extend(self._buffer[self._offset : self._offset + take])
            self._offset += take
            remaining -= take
            if self._offset >= self.block_size and remaining:
                self._block_index += 1
                self._offset = 0
                self._load_block()
        self.counter += count
        return out

    def state(self) -> dict[str, int]:
        """Return the bounded, JSON-serializable stream state."""
        return {
            "seed": self.seed,
            "stream_id": self.stream_id,
            "block_size": self.block_size,
            "counter": self.counter,
        }

    @classmethod
    def from_state(cls, state: dict[str, int]) -> "GaussianStream":
        return cls(
            seed=state["seed"],
            stream_id=state["stream_id"],
            block_size=state["block_size"],
            counter=state["counter"],
        )
