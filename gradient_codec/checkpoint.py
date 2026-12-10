"""Small, atomic codec checkpoint storage."""

from __future__ import annotations

import json
import os
import tempfile
from array import array
from pathlib import Path
from typing import Iterable, Sequence

from .session import CodecSession


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def save_codec_checkpoint(
    directory: str | Path,
    *,
    uid: str,
    step: int,
    parameter_count: int,
    worker_count: int,
    reconcile_every: int,
    block_size: int,
    sessions: Sequence[CodecSession],
    parameters: array[float] | None = None,
) -> dict[str, object]:
    """Save parameters and compact codec state at a reconciliation boundary."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    if parameters is not None:
        _atomic_write(target / "parameters.f64", array("d", parameters).tobytes())

    ledger_bytes = sum(session.persistent_state_bytes() for session in sessions)
    pending_bytes = sum(len(session.pending_error) * 8 for session in sessions)
    manifest = {
        "format": "cross-worker-gradient-codec-checkpoint/v1",
        "uid": uid,
        "step": step,
        "parameter_count": parameter_count,
        "worker_count": worker_count,
        "reconcile_every": reconcile_every,
        "block_size": block_size,
        "codec_ledger_bytes": ledger_bytes,
        "runtime_pending_error_bytes": pending_bytes,
        "sessions": [
            {
                "worker_id": session.worker_id,
                "length": session.length,
                "step": session.step,
                "reconciliation_count": session.reconciliation_count,
                "ledger_bits_bytes": session.persistent_state_bytes(),
                "total_subquantum_values": session.total_subquantum,
            }
            for session in sessions
        ],
    }
    _atomic_write(
        target / "codec-checkpoint.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return manifest


def checkpoint_extra_bytes(directory: str | Path) -> int:
    """Sum saved checkpoint bytes except the lossless parameter tensor."""
    root = Path(directory)
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and path.name != "parameters.f64":
            total += path.stat().st_size
    return total
