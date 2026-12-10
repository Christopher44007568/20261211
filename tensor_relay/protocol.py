"""Wire protocol objects and transport exceptions."""

from __future__ import annotations

from dataclasses import dataclass


class RelayError(RuntimeError):
    """Base class for transmission and recovery failures."""


class LinkDisconnected(RelayError):
    """The link cannot accept a frame until it is reconnected."""


class AckLost(RelayError):
    """The receiver committed the frame but its acknowledgement was lost."""


class FrameLost(RelayError):
    """A frame was lost before the receiver committed it."""


class ChecksumError(RelayError):
    """A frame payload failed its integrity check."""


@dataclass
class TensorFrame:
    """One logically unique tensor transmission.

    ``message_id`` is stable across retries.  The receiver uses it for
    idempotent commit and never counts a retry as a new training record.
    """

    message_id: str
    session_id: str
    link_id: str
    batch_id: int
    boundary_id: int
    payload: bytes
    checksum: str
    raw_bytes: int
    attempt: int = 1

    def retry(self) -> "TensorFrame":
        self.attempt += 1
        return self


def make_message_id(session_id: str, batch_id: int, boundary_id: int) -> str:
    return f"{session_id}:batch-{batch_id:04d}:boundary-{boundary_id:02d}"
