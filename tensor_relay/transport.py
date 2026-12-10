"""In-process links with deterministic disconnect and retry faults."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from .codec import CodecPayload
from .protocol import (
    AckLost,
    ChecksumError,
    FrameLost,
    LinkDisconnected,
    TensorFrame,
    make_message_id,
)
from .recovery import IdempotentReceiver, ReceivedTensor


def build_frame(
    session_id: str,
    batch_id: int,
    boundary_id: int,
    payload: CodecPayload,
    attempt: int = 1,
) -> TensorFrame:
    return TensorFrame(
        message_id=make_message_id(session_id, batch_id, boundary_id),
        session_id=session_id,
        link_id=f"boundary-{boundary_id:02d}",
        batch_id=batch_id,
        boundary_id=boundary_id,
        payload=payload.data,
        checksum=payload.payload_digest,
        raw_bytes=payload.raw_bytes,
        attempt=attempt,
    )


def deliver_with_retry(
    link: "FaultInjectingLink",
    frame: TensorFrame,
    max_attempts: int = 6,
) -> ReceivedTensor:
    """Deliver one logical frame, retrying only transport-acknowledgement faults."""

    while True:
        try:
            return link.transmit(frame)
        except (AckLost, FrameLost):
            if frame.attempt >= max_attempts:
                raise
            frame.retry()


class FaultInjectingLink:
    """A directed in-process link with explicit connectivity and fault hooks."""

    def __init__(
        self,
        link_id: str,
        receiver: IdempotentReceiver,
        bandwidth_bytes_per_second: float | None = None,
        latency_s: float = 0.0,
    ) -> None:
        self.link_id = link_id
        self.receiver = receiver
        self.bandwidth_bytes_per_second = bandwidth_bytes_per_second
        self.latency_s = latency_s
        self.connected = True

        self.wire_bytes = 0
        self.attempt_bytes = 0
        self.retransmit_bytes = 0
        self.message_attempts = 0
        self.ack_losses = 0
        self.frame_losses = 0
        self.disconnect_count = 0

        self._ack_lost_ids: set[str] = set()
        self._frame_lost_ids: set[str] = set()
        self._credit = 0.0

    def disconnect(self) -> None:
        if self.connected:
            self.connected = False
            self.disconnect_count += 1

    def reconnect(self) -> None:
        self.connected = True

    def schedule_ack_loss(self, message_id: str) -> None:
        self._ack_lost_ids.add(message_id)

    def schedule_frame_loss(self, message_id: str) -> None:
        self._frame_lost_ids.add(message_id)

    def _pace(self, nbytes: int) -> None:
        self.wire_bytes += nbytes
        if self.bandwidth_bytes_per_second is None:
            return
        self._credit += nbytes / self.bandwidth_bytes_per_second + self.latency_s
        if self._credit >= 2.0e-3:
            time.sleep(self._credit)
            self._credit = 0.0

    def flush_pacing(self) -> None:
        if self._credit > 0.0:
            time.sleep(self._credit)
            self._credit = 0.0

    def transmit(self, frame: TensorFrame) -> ReceivedTensor:
        if not self.connected:
            raise LinkDisconnected(f"{self.link_id} is disconnected")

        actual_checksum = hashlib.sha256(frame.payload).hexdigest()
        if actual_checksum != frame.checksum:
            raise ChecksumError(f"checksum mismatch for {frame.message_id}")

        self._pace(len(frame.payload))
        self.attempt_bytes += len(frame.payload)
        self.message_attempts += 1
        if frame.attempt > 1:
            self.retransmit_bytes += len(frame.payload)

        if frame.message_id in self._frame_lost_ids and frame.attempt == 1:
            self._frame_lost_ids.remove(frame.message_id)
            self.frame_losses += 1
            raise FrameLost(f"frame {frame.message_id} was lost")

        received = self.receiver.receive(frame)

        if frame.message_id in self._ack_lost_ids:
            self._ack_lost_ids.remove(frame.message_id)
            self.ack_losses += 1
            raise AckLost(f"acknowledgement for {frame.message_id} was lost")

        return received


@dataclass
class PacedLink:
    """Alpha-beta byte pacing used by the throughput benchmark."""

    bandwidth_bytes_per_second: float
    latency_s: float = 0.0
    sleep_threshold_s: float = 2.0e-3

    def __post_init__(self) -> None:
        self.wire_bytes = 0
        self._credit = 0.0

    def pace(self, nbytes: int) -> None:
        self.wire_bytes += nbytes
        self._credit += nbytes / self.bandwidth_bytes_per_second + self.latency_s
        if self._credit >= self.sleep_threshold_s:
            time.sleep(self._credit)
            self._credit = 0.0

    def flush(self) -> None:
        if self._credit > 0.0:
            time.sleep(self._credit)
            self._credit = 0.0
