"""Independent recovery: materialize a merged state into an empty directory.

The recovery phase starts from an empty output directory and never depends
on in-memory state left by a previous process.  It re-discovers snapshots on
disk, validates them, runs the merge and writes the merged parameter state
plus a recovery report atomically.  A wall-clock guard makes the "<= 10 s"
budget explicit and testable.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import SnapshotFormatError
from .merger import CHUNK_SIZE, SnapshotSynchronizer
from .model import MergeResult, TensorSpec
from .snapshot import MANIFEST_NAME, discover_snapshots
from .snapshot import _sha256_file

RECOVERY_REPORT = "recovery.json"


def wait_for_members(
    input_roots: Iterable[str | Path],
    expected_members: Iterable[str],
    *,
    specs: Sequence[TensorSpec] | None = None,
    min_version: int = 0,
    known_members: Iterable[str] | None = None,
    timeout_seconds: float = 30.0,
    poll_interval_seconds: float = 0.05,
    chunk_size: int = CHUNK_SIZE,
) -> SnapshotSynchronizer:
    """Poll disk until every expected member has a verified winning snapshot.

    Each poll rediscovers snapshot directories and runs the same manifest and
    checksum validation as recovery.  This gives a slow or reconnecting member
    time to finish writing and verifying its snapshot without treating a
    partially written directory as input.  The returned synchronizer contains
    the accepted ledger and rejection report from the final poll.
    """

    expected = {str(member) for member in expected_members}
    if not expected:
        raise ValueError("expected_members must contain at least one member id")
    if timeout_seconds < 0:
        raise ValueError("timeout_seconds must be non-negative")
    if poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be positive")

    deadline = time.monotonic() + timeout_seconds
    synchronizer: SnapshotSynchronizer | None = None
    while True:
        directories = discover_snapshots(list(input_roots))
        synchronizer = SnapshotSynchronizer(
            specs,
            min_version=min_version,
            known_members=known_members,
            chunk_size=chunk_size,
        )
        for directory in directories:
            synchronizer.ingest_directory(directory)

        if expected <= set(synchronizer.winning_members):
            return synchronizer

        if time.monotonic() >= deadline:
            missing = sorted(expected - set(synchronizer.winning_members))
            raise TimeoutError(
                f"timed out waiting for members {missing}; "
                f"last winners={list(synchronizer.winning_members)}"
            )
        time.sleep(poll_interval_seconds)


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    elapsed_seconds: float
    wait_seconds: float
    output_dir: str
    version: int
    member_count: int
    total_sample_count: int
    included: list
    rejected: list

    def to_dict(self) -> dict:
        return {
            "elapsed_seconds": self.elapsed_seconds,
            "wait_seconds": self.wait_seconds,
            "output_dir": self.output_dir,
            "version": self.version,
            "member_count": self.member_count,
            "total_sample_count": self.total_sample_count,
            "included": [asdict(item) for item in self.included],
            "rejected": [
                {
                    "path": item.path,
                    "member_id": item.member_id,
                    "version": item.version,
                    "reason": item.reason.value,
                    "detail": item.detail,
                }
                for item in self.rejected
            ],
        }


def recover(
    output_dir: str | Path,
    input_roots: Iterable[str | Path],
    *,
    specs: Sequence[TensorSpec] | None = None,
    min_version: int = 0,
    known_members: Iterable[str] | None = None,
    deadline_seconds: float = 10.0,
    chunk_size: int = CHUNK_SIZE,
    wait_for_members_ids: Iterable[str] | None = None,
    wait_timeout_seconds: float = 0.0,
    poll_interval_seconds: float = 0.05,
) -> tuple[MergeResult, RecoveryReport]:
    """Recover a merged state into a fresh empty directory.

    Raises :class:`SnapshotFormatError` if ``output_dir`` already holds
    recovery artifacts, enforcing the "independent merge in an empty
    directory" contract.  Raises ``TimeoutError`` if the budget is exceeded.
    """

    output = Path(output_dir)
    _ensure_empty_output(output)

    wait_seconds = 0.0
    if wait_for_members_ids is not None:
        wait_started = time.perf_counter()
        wait_for_members(
            input_roots,
            wait_for_members_ids,
            specs=specs,
            min_version=min_version,
            known_members=known_members,
            timeout_seconds=wait_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            chunk_size=chunk_size,
        )
        wait_seconds = time.perf_counter() - wait_started

    started = time.perf_counter()

    directories = discover_snapshots(list(input_roots))
    synchronizer = SnapshotSynchronizer(
        specs,
        min_version=min_version,
        known_members=known_members,
        chunk_size=chunk_size,
    )
    for directory in directories:
        synchronizer.ingest_directory(directory)

    result, tensor_index = synchronizer.merge_to_directory(output)
    _finalize_manifest(output, result, tensor_index)
    # Release every in-memory handle before finishing the timed region; the
    # authoritative state now lives only on disk.
    del synchronizer

    elapsed = time.perf_counter() - started
    if elapsed > deadline_seconds:
        raise TimeoutError(
            f"recovery took {elapsed:.3f}s, budget is {deadline_seconds}s"
        )

    report = RecoveryReport(
        elapsed_seconds=elapsed,
        wait_seconds=wait_seconds,
        output_dir=str(output),
        version=result.version,
        member_count=result.member_count,
        total_sample_count=result.total_sample_count,
        included=result.included,
        rejected=result.rejected,
    )
    _write_report(output, report)
    return result, report


def _ensure_empty_output(output: Path) -> None:
    if output.exists() and not output.is_dir():
        raise SnapshotFormatError(f"{output}: output path is not a directory")
    output.mkdir(parents=True, exist_ok=True)
    blockers = [
        entry
        for entry in output.iterdir()
        if entry.name not in {".", ".."}
    ]
    if blockers:
        names = sorted(entry.name for entry in blockers)
        raise SnapshotFormatError(
            f"{output}: output directory must be empty, found {names}"
        )


def _finalize_manifest(output: Path, result: MergeResult, index: dict) -> None:
    for entry in index.values():
        entry["sha256"] = _sha256_file(output / entry["file"])
    manifest = {
        "format": "snapmerge/merged/1",
        "version": result.version,
        "total_sample_count": result.total_sample_count,
        "member_count": result.member_count,
        "tensors": dict(sorted(index.items())),
    }
    manifest_path = output / MANIFEST_NAME
    tmp = manifest_path.with_name(MANIFEST_NAME + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2)
        handle.flush()
        os.replace(tmp, manifest_path)


def _write_report(output: Path, report: RecoveryReport) -> None:
    target = output / RECOVERY_REPORT
    tmp = target.with_name(RECOVERY_REPORT + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, sort_keys=True, indent=2)
        handle.flush()
        os.replace(tmp, target)
