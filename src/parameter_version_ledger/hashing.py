from __future__ import annotations

import hashlib
from array import array
from typing import Mapping

from .model import Update


GENESIS_HASH = "GENESIS"


def _feed(hasher: "hashlib._Hash", value: object) -> None:
    hasher.update(repr(value).encode("utf-8"))


def update_hash(update: Update) -> str:
    hasher = hashlib.sha256()
    _feed(hasher, update.operation_id)
    for index in sorted(update.deltas):
        _feed(hasher, (index, float(update.deltas[index])))
    return hasher.hexdigest()


def double_state_hash(values: array) -> str:
    hasher = hashlib.sha256()
    hasher.update("array('d')".encode("utf-8"))
    hasher.update(values.tobytes())
    return hasher.hexdigest()


def int8_state_hash(values: array) -> str:
    hasher = hashlib.sha256()
    hasher.update("array('b')".encode("utf-8"))
    hasher.update(values.tobytes())
    return hasher.hexdigest()


def bytes_hash(values: bytes) -> str:
    hasher = hashlib.sha256()
    hasher.update(values)
    return hasher.hexdigest()


def commit_hash(
    worker_id: str,
    commit_id: str,
    update: Update,
    base_version: int,
    base_epoch: int,
    base_head_hash: str,
    low_precision_after: bytes,
) -> str:
    hasher = hashlib.sha256()
    for value in (
        worker_id,
        commit_id,
        update_hash(update),
        base_version,
        base_epoch,
        base_head_hash,
        bytes_hash(low_precision_after),
    ):
        _feed(hasher, value)
    return hasher.hexdigest()


def entry_hash(previous_hash: str, fields: Mapping[str, object]) -> str:
    hasher = hashlib.sha256()
    _feed(hasher, previous_hash)
    for key in sorted(fields):
        _feed(hasher, (key, fields[key]))
    return hasher.hexdigest()


def audit_hash(previous_hash: str, fields: Mapping[str, object]) -> str:
    hasher = hashlib.sha256()
    _feed(hasher, previous_hash)
    _feed(hasher, tuple((key, fields[key]) for key in sorted(fields)))
    return hasher.hexdigest()
