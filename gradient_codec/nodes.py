"""Worker validation, node health, and retryable links."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field
from typing import Protocol

from .errors import FrameError
from .framing import Frame, decode_frame, encode_frame

try:  # pragma: no cover - optional C hot kernel
    from .native import NATIVE_AVAILABLE, native_sanitize
except Exception:  # pragma: no cover
    NATIVE_AVAILABLE = False
    native_sanitize = None  # type: ignore[assignment]


@dataclass
class NodeReport:
    length: int
    nan_count: int = 0
    positive_inf_count: int = 0
    negative_inf_count: int = 0
    replacement_count: int = 0
    abs_max: float = 0.0
    l2_norm: float = 0.0
    extreme_count: int = 0
    healthy: bool = True
    reasons: list[str] = field(default_factory=list)


class NodeGuard:
    """Validate worker gradients and apply the deterministic safety policy."""

    @staticmethod
    def inspect(values: array[float] | list[float]) -> NodeReport:
        report = NodeReport(length=len(values))
        sum_squares = 0.0
        for value in values:
            if math.isnan(value):
                report.nan_count += 1
                report.healthy = False
                report.reasons.append("nan-gradient")
            elif math.isinf(value):
                if value > 0:
                    report.positive_inf_count += 1
                else:
                    report.negative_inf_count += 1
                report.healthy = False
                report.reasons.append("infinite-gradient")
            else:
                magnitude = abs(value)
                report.abs_max = max(report.abs_max, magnitude)
                sum_squares += value * value
        report.l2_norm = math.sqrt(sum_squares)
        return report

    @staticmethod
    def sanitize(
        values: array[float] | list[float],
        *,
        replace_non_finite: bool = True,
        extreme_threshold: float | None = None,
    ) -> tuple[array[float], NodeReport]:
        """Return a finite gradient and its inspection report.

        Finite outliers are preserved.  The block codec isolates them instead
        of allowing one extreme coordinate to coarsen an entire normal block.
        Non-finite values are replaced by zero under the default policy and
        counted so the event remains visible in acceptance reports.
        """
        if NATIVE_AVAILABLE and native_sanitize is not None:
            try:
                sanitized, stats = native_sanitize(values)
                report = NodeReport(
                    length=len(values),
                    nan_count=stats["nan_count"],
                    positive_inf_count=stats["positive_inf_count"],
                    negative_inf_count=stats["negative_inf_count"],
                    replacement_count=stats["replacement_count"],
                    abs_max=stats["abs_max"],
                    l2_norm=stats["l2_norm"],
                    healthy=(
                        stats["nan_count"] == 0
                        and stats["positive_inf_count"] == 0
                        and stats["negative_inf_count"] == 0
                    ),
                )
                if report.nan_count:
                    report.reasons.append("nan-gradient")
                if report.positive_inf_count or report.negative_inf_count:
                    report.reasons.append("infinite-gradient")
                if extreme_threshold is not None:
                    report.extreme_count = sum(abs(float(value)) > extreme_threshold for value in sanitized)
                return sanitized, report
            except Exception:
                pass

        report = NodeGuard.inspect(values)
        sanitized = array("d", [0.0]) * len(values)
        for index, value in enumerate(values):
            if not math.isfinite(value):
                report.replacement_count += 1
                sanitized[index] = 0.0
                continue
            sanitized[index] = value
            if extreme_threshold is not None and abs(value) > extreme_threshold:
                report.extreme_count += 1

        if report.nan_count or report.positive_inf_count or report.negative_inf_count:
            report.healthy = False
        return sanitized, report


class Transport(Protocol):
    def transmit(self, frame_bytes: bytes) -> bytes | None:
        """Transmit one frame.  Return the received bytes or ``None`` on drop."""


class InMemoryLink:
    """Lossless in-process transport used by the canonical benchmark."""

    def transmit(self, frame_bytes: bytes) -> bytes:
        return frame_bytes


class CorruptOnceLink:
    """Corrupt the first payload byte on the first transmission attempt."""

    def __init__(self, corrupt_count: int = 1, flip_byte_offset: int = 20) -> None:
        self.corrupt_count = int(corrupt_count)
        self.flip_byte_offset = int(flip_byte_offset)
        self.attempts = 0
        self.corruptions = 0

    def transmit(self, frame_bytes: bytes) -> bytes:
        self.attempts += 1
        if self.corruptions < self.corrupt_count:
            corrupted = bytearray(frame_bytes)
            index = min(self.flip_byte_offset, len(corrupted) - 1)
            corrupted[index] ^= 0xFF
            self.corruptions += 1
            return bytes(corrupted)
        return frame_bytes


class DropOnceLink:
    """Drop the first transmission and deliver later attempts."""

    def __init__(self, drop_count: int = 1) -> None:
        self.drop_count = int(drop_count)
        self.attempts = 0
        self.drops = 0

    def transmit(self, frame_bytes: bytes) -> bytes | None:
        self.attempts += 1
        if self.drops < self.drop_count:
            self.drops += 1
            return None
        return frame_bytes


def send_reliable(
    link: Transport,
    frame: Frame | bytes,
    *,
    max_attempts: int = 4,
) -> tuple[bytes, Frame]:
    """Send a frame with CRC validation and deterministic retries."""
    frame_bytes = frame if isinstance(frame, bytes) else encode_frame(
        frame.worker_id, frame.step, frame.kind, frame.payload, frame.seq
    )
    last_error: Exception | None = None
    for _ in range(max(1, max_attempts)):
        received = link.transmit(frame_bytes)
        if received is None:
            last_error = FrameError("transport dropped frame")
            continue
        try:
            decoded = decode_frame(received)
        except FrameError as error:
            last_error = error
            continue
        return received, decoded
    raise FrameError(f"frame failed after {max_attempts} attempts: {last_error}")


@dataclass
class WorkerNode:
    rank: int
    start: int
    end: int
    state: str = "healthy"
    last_step: int = 0
    replacements: int = 0

    @property
    def length(self) -> int:
        return self.end - self.start

    def mark_failed(self) -> None:
        self.state = "failed"

    def replace(self) -> "WorkerNode":
        replacement = WorkerNode(
            rank=self.rank,
            start=self.start,
            end=self.end,
            state="healthy",
            last_step=self.last_step,
            replacements=self.replacements + 1,
        )
        return replacement
