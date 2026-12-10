"""Small immutable result objects used by the public API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import MMDBError


@dataclass(frozen=True)
class PathStep:
    """One search-tree record followed by a lookup.

    ``record_offset`` is the absolute file position of the record field, not
    the node.  ``next_node`` is the raw record value: a node number, the empty
    sentinel, or a data pointer.
    """

    depth: int
    bit: int
    node: int
    record_offset: int
    record_value: int
    kind: str
    next_node: int | None = None
    data_offset: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "depth": self.depth,
            "bit": self.bit,
            "node": self.node,
            "record_offset": self.record_offset,
            "record_value": self.record_value,
            "kind": self.kind,
        }
        if self.next_node is not None:
            result["next_node"] = self.next_node
        if self.data_offset is not None:
            result["data_offset"] = self.data_offset
        return result


@dataclass(frozen=True)
class PointerStep:
    """One data-section pointer follow."""

    control_offset: int
    target_offset: int
    depth: int

    def to_dict(self) -> dict[str, int]:
        return {
            "control_offset": self.control_offset,
            "target_offset": self.target_offset,
            "depth": self.depth,
        }


@dataclass
class LookupResult:
    """Result and diagnostic trace for one address lookup."""

    address: str
    version: int
    record: Any = None
    found: bool = False
    prefix_len: int = 0
    path: list[PathStep] = field(default_factory=list)
    pointers: list[PointerStep] = field(default_factory=list)
    data_pointer: int | None = None
    data_offset: int | None = None
    error: MMDBError | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "address": self.address,
            "version": self.version,
            "found": self.found,
            "prefix_len": self.prefix_len,
            "record": self.record,
            "path": [step.to_dict() for step in self.path],
            "pointers": [step.to_dict() for step in self.pointers],
        }
        if self.data_pointer is not None:
            result["data_pointer"] = self.data_pointer
        if self.data_offset is not None:
            result["data_offset"] = self.data_offset
        if self.error is not None:
            result["error"] = self.error.to_dict()
        return result
