"""Durable checkpoint and node-contribution journal."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from array import array
from pathlib import Path
from typing import Any, Iterable

from .errors import CheckpointError
from .model import CHECKPOINT_FORMAT, JOURNAL_FORMAT, AffineParameters, canonical_json, stable_fingerprint

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_segment(value: str) -> str:
    text = str(value)
    cleaned = _SAFE.sub("_", text).strip("._")
    if not cleaned or len(cleaned) > 96:
        return "id-" + stable_fingerprint(text)[:16]
    return cleaned


class CheckpointStore:
    """JSON metadata plus raw float64 affine parameters.

    Every JSON replacement is atomic.  Node phase-one contributions are stored
    separately so a resumed coordinator can reuse durable local statistics without
    requiring all nodes to restart.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.journal_dir = self.path / "journal"
        self.batches_dir = self.path / "batches"
        self.path.mkdir(parents=True, exist_ok=True)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.batches_dir.mkdir(parents=True, exist_ok=True)

    @property
    def checkpoint_path(self) -> Path:
        return self.path / "checkpoint.json"

    @property
    def gamma_path(self) -> Path:
        return self.path / "gamma.float64.bin"

    @property
    def beta_path(self) -> Path:
        return self.path / "beta.float64.bin"

    def atomic_write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    def read_json(self, path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise CheckpointError(f"checkpoint file does not exist: {path}") from exc
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"corrupt JSON checkpoint {path}: {exc}") from exc

    def write_checkpoint(self, state: dict[str, Any]) -> None:
        payload = dict(state)
        payload["format"] = CHECKPOINT_FORMAT
        payload["checksum"] = stable_fingerprint(
            {key: value for key, value in payload.items() if key not in {"format", "checksum"}}
        )
        self.atomic_write_json(self.checkpoint_path, payload)

    def read_checkpoint(self) -> dict[str, Any]:
        payload = self.read_json(self.checkpoint_path)
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise CheckpointError(f"unsupported checkpoint format: {payload.get('format')!r}")
        checksum = payload.get("checksum")
        expected = stable_fingerprint(
            {key: value for key, value in payload.items() if key not in {"format", "checksum"}}
        )
        if checksum != expected:
            raise CheckpointError("checkpoint checksum mismatch")
        return payload

    def has_checkpoint(self) -> bool:
        return self.checkpoint_path.is_file()

    def write_affine(self, affine: AffineParameters) -> None:
        self._write_raw(self.gamma_path, affine.gamma)
        self._write_raw(self.beta_path, affine.beta)

    def load_affine(self, channels: int) -> AffineParameters:
        gamma = self._read_raw(self.gamma_path)
        beta = self._read_raw(self.beta_path)
        if len(gamma) != channels or len(beta) != channels:
            raise CheckpointError("affine parameter length does not match GroupPlan")
        return AffineParameters(gamma, beta)

    @staticmethod
    def _write_raw(path: Path, values: array[float]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                values.tofile(handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _read_raw(path: Path) -> array[float]:
        values = array("d")
        try:
            values.frombytes(path.read_bytes())
        except FileNotFoundError as exc:
            raise CheckpointError(f"missing raw parameter file: {path}") from exc
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"corrupt raw parameter file {path}: {exc}") from exc
        return values

    def contribution_path(self, batch_id: str, topology_hash: str, node_id: str) -> Path:
        return (
            self.journal_dir
            / safe_segment(batch_id)
            / safe_segment(topology_hash[:24])
            / f"{safe_segment(node_id)}.json"
        )

    def write_contribution(
        self,
        batch_id: str,
        topology_hash: str,
        contribution: dict[str, Any],
    ) -> Path:
        payload = dict(contribution)
        payload["format"] = JOURNAL_FORMAT
        payload["batch_id"] = batch_id
        payload["topology_fingerprint"] = topology_hash
        payload["digest"] = stable_fingerprint(
            {key: value for key, value in payload.items() if key not in {"format", "digest"}}
        )
        path = self.contribution_path(batch_id, topology_hash, str(payload["node_id"]))
        self.atomic_write_json(path, payload)
        return path

    def read_contribution(self, batch_id: str, topology_hash: str, node_id: str) -> dict[str, Any]:
        path = self.contribution_path(batch_id, topology_hash, node_id)
        payload = self.read_json(path)
        if payload.get("format") != JOURNAL_FORMAT:
            raise CheckpointError(f"unsupported contribution format for {node_id}")
        digest = payload.get("digest")
        expected = stable_fingerprint(
            {key: value for key, value in payload.items() if key not in {"format", "digest"}}
        )
        if digest != expected:
            raise CheckpointError(f"node contribution checksum mismatch for {node_id}")
        if payload.get("batch_id") != batch_id or payload.get("topology_fingerprint") != topology_hash:
            raise CheckpointError("node contribution belongs to another batch/topology")
        return payload

    def list_contribution_node_ids(self, batch_id: str, topology_hash: str) -> list[str]:
        directory = self.journal_dir / safe_segment(batch_id) / safe_segment(topology_hash[:24])
        if not directory.is_dir():
            return []
        return sorted(path.stem for path in directory.glob("*.json"))

    def mark_batch_completed(self, batch_id: str, summary: dict[str, Any]) -> Path:
        path = self.batches_dir / f"{safe_segment(batch_id)}.json"
        self.atomic_write_json(path, {"batch_id": batch_id, "completed": True, "summary": summary})
        return path

    def is_batch_completed(self, batch_id: str) -> bool:
        return (self.batches_dir / f"{safe_segment(batch_id)}.json").is_file()

    def completed_batch_ids(self) -> list[str]:
        return sorted(path.stem for path in self.batches_dir.glob("*.json"))

    def verify_journal_digest(self, payload: dict[str, Any]) -> bool:
        digest = payload.get("digest")
        expected = stable_fingerprint(
            {key: value for key, value in payload.items() if key not in {"format", "digest"}}
        )
        return digest == expected


def sha256_bytes(values: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in values:
        digest.update(chunk)
    return digest.hexdigest()


def json_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
