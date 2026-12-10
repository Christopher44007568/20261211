"""Stable error objects with absolute offsets into the database file."""

from __future__ import annotations

from typing import Any


class MMDBError(Exception):
    """Base class for database errors.

    ``offset`` is an absolute byte offset into the complete database file.
    Truncation errors point at the first byte that is missing.  A bad record
    value points at the record field that supplied it.  A bad data value
    points at its control byte unless a more specific missing byte range is
    known.
    """

    code = "mmdb_error"

    def __init__(
        self,
        message: str,
        offset: int | None = None,
        *,
        code: str | None = None,
        path: tuple[int, ...] | list[int] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.offset = None if offset is None else int(offset)
        if code is not None:
            self.code = code
        self.path = tuple(path) if path is not None else ()

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.offset is not None:
            result["offset"] = self.offset
        if self.path:
            result["path"] = list(self.path)
        return result

    def __str__(self) -> str:
        if self.offset is None:
            return f"{self.code}: {self.message}"
        return f"{self.code} at offset {self.offset}: {self.message}"


class InvalidDatabaseError(MMDBError):
    """The database is structurally invalid or contains corrupt data."""

    code = "invalid_database"


class CorruptTreeError(InvalidDatabaseError):
    """The search tree contains an invalid or cyclic jump."""

    code = "corrupt_tree"


class CorruptPointerError(InvalidDatabaseError):
    """A data-section pointer is out of bounds or otherwise invalid."""

    code = "corrupt_pointer"


class TruncatedDataError(InvalidDatabaseError):
    """A declared field extends past the data section or file."""

    code = "truncated_data"


class CycleError(InvalidDatabaseError):
    """A pointer or container cycle was encountered."""

    code = "cycle"


class ResourceLimitError(InvalidDatabaseError):
    """A decode would exceed a configured work or memory bound."""

    code = "resource_limit"


class ReaderClosedError(ValueError):
    """A lookup was attempted after the reader was closed."""
