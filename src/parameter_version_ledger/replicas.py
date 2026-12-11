from __future__ import annotations

from array import array
from typing import Mapping

from .hashing import double_state_hash, int8_state_hash
from .model import Proposal, Update, validate_dimensions, validate_scale


class FullPrecisionReplica:
    """Reference replica used to verify the high-precision trajectory."""

    def __init__(self, dimensions: int) -> None:
        validate_dimensions(dimensions)
        self._values = array("d", [0.0]) * dimensions

    @property
    def dimensions(self) -> int:
        return len(self._values)

    @property
    def values(self) -> array:
        return self._values

    @property
    def state_hash(self) -> str:
        return double_state_hash(self._values)

    def apply(self, update: Update) -> None:
        for index, delta in update.deltas.items():
            if index >= len(self._values):
                raise IndexError(f"delta index {index} is outside {len(self._values)} dimensions")
            self._values[index] += float(delta)

    def snapshot(self) -> list[float]:
        return list(self._values)


class LowPrecisionWorker:
    """int8 working copy that proposes deterministic quantized updates."""

    def __init__(self, worker_id: str, dimensions: int, scale: float) -> None:
        validate_dimensions(dimensions)
        validate_scale(scale)
        if not worker_id:
            raise ValueError("worker_id must be non-empty")
        self.worker_id = worker_id
        self.scale = float(scale)
        self._values = array("b", [0]) * dimensions
        self.base_version = 0
        self.base_epoch = 0
        self.base_head_hash = "GENESIS"

    @property
    def dimensions(self) -> int:
        return len(self._values)

    @property
    def values(self) -> array:
        return self._values

    def attach_state(self, values: array) -> None:
        if len(values) != len(self._values):
            raise ValueError("attached state does not match worker dimensions")
        self._values = values

    @property
    def state_hash(self) -> str:
        return int8_state_hash(self._values)

    def sync_from(
        self,
        *,
        version: int,
        epoch: int,
        head_hash: str,
        master_values: array,
    ) -> None:
        if len(master_values) != len(self._values):
            raise ValueError("master snapshot does not match worker dimensions")
        if version < 0 or epoch < 0 or not head_hash:
            raise ValueError("invalid synchronization point")
        for index, master_value in enumerate(master_values):
            quantized = int(round(master_value / self.scale))
            self._values[index] = max(-128, min(127, quantized))
        self.base_version = version
        self.base_epoch = epoch
        self.base_head_hash = head_hash

    def plan(self, commit_id: str, update: Update) -> Proposal:
        if not commit_id:
            raise ValueError("commit_id must be non-empty")
        candidate = array("b", self._values)
        for index, delta in update.deltas.items():
            if index >= len(candidate):
                raise IndexError(f"delta index {index} is outside {len(candidate)} dimensions")
            candidate[index] = self._saturate(candidate[index] + self.quantize(delta))
        return Proposal(
            worker_id=self.worker_id,
            commit_id=commit_id,
            update=update,
            base_version=self.base_version,
            base_epoch=self.base_epoch,
            base_head_hash=self.base_head_hash,
            low_precision_after=bytes(candidate),
        )

    def accept_proposal(self, proposal: Proposal, version: int, epoch: int, head_hash: str) -> None:
        if proposal.worker_id != self.worker_id:
            raise ValueError("proposal belongs to another worker")
        if (
            proposal.base_version != self.base_version
            or proposal.base_epoch != self.base_epoch
            or proposal.base_head_hash != self.base_head_hash
        ):
            raise ValueError("proposal is not based on the current worker position")
        self._values[:] = array("b", proposal.low_precision_after)
        self.base_version = version
        self.base_epoch = epoch
        self.base_head_hash = head_hash

    def quantize(self, delta: float) -> int:
        return max(-128, min(127, int(round(float(delta) / self.scale))))

    def _saturate(self, value: int) -> int:
        return max(-128, min(127, value))


def apply_low_precision_update(
    values: array,
    deltas: Mapping[int, float],
    scale: float,
) -> None:
    for index, delta in deltas.items():
        if index >= len(values):
            raise IndexError(f"delta index {index} is outside {len(values)} dimensions")
        quantized = int(round(float(delta) / scale))
        values[index] = max(-128, min(127, values[index] + quantized))


def maximum_absolute_error(actual: array, expected: array) -> float:
    if len(actual) != len(expected):
        raise ValueError("state dimensions do not match")
    return max((abs(actual[index] - expected[index]) for index in range(len(actual))), default=0.0)
