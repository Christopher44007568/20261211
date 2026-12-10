"""Exact, read-only MaxMind DB reader.

Public API
----------

``open_database(path)`` / ``Reader(path)``
    Open a database through a read-only ``mmap``.
``reader.get(ip)``
    Return the decoded record or ``None``.
``reader.get_with_prefix_len(ip)``
    Return ``(record, prefix_len)``.
``reader.lookup_trace(ip)``
    Return the record together with the full search-tree and data-pointer path.
``reader.try_lookup(ip)``
    Like ``lookup_trace`` but returns structural errors in ``result.error``.

All corruption errors carry absolute file offsets.  A cycle stops at a fixed
address-depth or container-depth bound and raises instead of returning a
partial value.
"""

from __future__ import annotations

from .const import MODE_AUTO, MODE_FD, MODE_FILE, MODE_MEMORY, MODE_MMAP
from .decoder import Decoder
from .errors import (
    CorruptPointerError,
    CorruptTreeError,
    CycleError,
    InvalidDatabaseError,
    MMDBError,
    ReaderClosedError,
    ResourceLimitError,
    TruncatedDataError,
)
from .model import LookupResult, PathStep, PointerStep
from .reader import Metadata, Reader, open_database

__version__ = "0.1.0"

MMDBReader = Reader
open_reader = open_database

__all__ = [
    "Reader",
    "MMDBReader",
    "Metadata",
    "open_database",
    "open_reader",
    "Decoder",
    "LookupResult",
    "PathStep",
    "PointerStep",
    "MMDBError",
    "InvalidDatabaseError",
    "CorruptTreeError",
    "CorruptPointerError",
    "TruncatedDataError",
    "CycleError",
    "ResourceLimitError",
    "ReaderClosedError",
    "MODE_AUTO",
    "MODE_MMAP",
    "MODE_FILE",
    "MODE_MEMORY",
    "MODE_FD",
    "__version__",
]
