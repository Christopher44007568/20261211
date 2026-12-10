"""Stateful BIO/BIOES tag parsing with global token offsets.

The parser is intentionally small and allocation-light.  A parser instance
can be fed consecutive chunks for one sequence; only the single entity that
is open at a chunk boundary is retained.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Iterable, Sequence

from .model import Entity


class TagScheme(str, Enum):
    AUTO = "auto"
    BIO = "bio"
    BIOES = "bioes"
    RAW = "raw"


_OUTSIDE_CODES = {0}
_BEGIN = 1
_INSIDE = 2
_END = 3
_SINGLE = 4
_RAW = -1

_PREFIX_CODES = {
    "B": _BEGIN,
    "I": _INSIDE,
    "E": _END,
    "S": _SINGLE,
    "O": 0,
}

_TAG_CACHE: dict[str, tuple[int, str]] = {}


def decode_tag(tag: Any) -> tuple[int, str]:
    """Decode one tag as ``(kind, entity_type)``.

    ``kind`` is one of ``0`` outside, ``1`` B, ``2`` I, ``3`` E, ``4`` S,
    or ``-1`` for a raw entity-type label.  Missing values and empty strings
    are treated as outside tags.
    """

    if tag is None:
        return 0, ""
    if isinstance(tag, int) and not isinstance(tag, bool):
        # Numeric labels are not a chunk encoding by themselves.  Keeping the
        # textual form lets callers use stable integer label vocabularies.
        text = str(tag)
    elif isinstance(tag, str):
        text = tag
    else:
        text = str(tag)

    cached = _TAG_CACHE.get(text)
    if cached is not None:
        return cached

    stripped = text.strip()
    if not stripped or stripped.upper() in {"O", "OUT", "OUTSIDE", "NONE", "NULL", "NA", "N/A", "-"}:
        result = (0, "")
        _TAG_CACHE[text] = result
        return result

    separator = -1
    for index, char in enumerate(stripped):
        if char in "-_|: /":
            separator = index
            break

    if separator > 0:
        prefix = stripped[:separator].upper()
        entity_type = stripped[separator + 1 :].strip()
        code = _PREFIX_CODES.get(prefix, _RAW)
        if code != _RAW and entity_type:
            result = (code, entity_type)
            _TAG_CACHE[text] = result
            return result

    result = (_RAW, stripped)
    _TAG_CACHE[text] = result
    return result


def parse_tags(
    sequence_id: str,
    tags: Sequence[Any],
    *,
    offset: int = 0,
    scheme: str | TagScheme = TagScheme.AUTO,
) -> list[Entity]:
    """Parse a complete tag sequence into canonical half-open entities."""

    parser = TagStreamParser(sequence_id, scheme=scheme)
    entities = parser.feed(tags, offset=offset)
    entities.extend(parser.finish())
    return entities


class TagStreamParser:
    """Incremental chunk-tag parser for one side of one sequence."""

    __slots__ = (
        "sequence_id",
        "scheme",
        "open_start",
        "open_label",
        "last_end",
        "_resolved_scheme",
    )

    def __init__(self, sequence_id: str, scheme: str | TagScheme = TagScheme.AUTO) -> None:
        self.sequence_id = str(sequence_id)
        self.scheme = scheme if isinstance(scheme, TagScheme) else TagScheme(str(scheme).lower())
        self.open_start = -1
        self.open_label: str | None = None
        self.last_end = 0
        self._resolved_scheme: TagScheme | None = None

    @property
    def has_open_entity(self) -> bool:
        return self.open_label is not None

    @property
    def active_entity_count(self) -> int:
        return 1 if self.open_label is not None else 0

    def feed(self, tags: Iterable[Any], offset: int = 0) -> list[Entity]:
        """Consume one aligned chunk and return entities closed in it."""

        entities: list[Entity] = []
        append_entity = entities.append
        sequence_id = self.sequence_id
        scheme = self.scheme
        open_start = self.open_start
        open_label = self.open_label
        resolved = self._resolved_scheme
        last_end = self.last_end

        for index, tag in enumerate(tags):
            position = offset + index
            code, label = decode_tag(tag)

            if scheme is TagScheme.RAW:
                effective = TagScheme.RAW
            elif scheme is TagScheme.BIO:
                effective = TagScheme.BIO
            elif scheme is TagScheme.BIOES:
                effective = TagScheme.BIOES
            else:
                if code == _RAW:
                    effective = TagScheme.RAW
                elif code in (_BEGIN, _INSIDE, _END, _SINGLE):
                    effective = TagScheme.BIOES
                else:
                    effective = resolved or TagScheme.BIOES
                if resolved is None and effective is not TagScheme.AUTO:
                    resolved = effective

            if effective is TagScheme.RAW:
                if code == 0:
                    if open_label is not None:
                        append_entity(Entity(sequence_id, open_start, position, open_label))
                        open_label = None
                        open_start = -1
                elif open_label is None:
                    open_start = position
                    open_label = label
                elif open_label == label:
                    # Consecutive raw labels form one run.
                    pass
                else:
                    append_entity(Entity(sequence_id, open_start, position, open_label))
                    open_start = position
                    open_label = label
            elif code == 0:
                if open_label is not None:
                    append_entity(Entity(sequence_id, open_start, position, open_label))
                    open_label = None
                    open_start = -1
            elif code == _BEGIN:
                if open_label is not None:
                    append_entity(Entity(sequence_id, open_start, position, open_label))
                open_start = position
                open_label = label
            elif code == _INSIDE:
                if open_label is not None and open_label == label:
                    pass
                else:
                    if open_label is not None:
                        append_entity(Entity(sequence_id, open_start, position, open_label))
                    # A continuation without a compatible B is deterministic
                    # recovery: it starts an entity at this token.
                    open_start = position
                    open_label = label
            elif code == _END:
                if open_label is not None and open_label == label:
                    append_entity(Entity(sequence_id, open_start, position + 1, open_label))
                    open_label = None
                    open_start = -1
                else:
                    if open_label is not None:
                        append_entity(Entity(sequence_id, open_start, position, open_label))
                    append_entity(Entity(sequence_id, position, position + 1, label))
                    open_label = None
                    open_start = -1
            elif code == _SINGLE:
                if open_label is not None:
                    append_entity(Entity(sequence_id, open_start, position, open_label))
                append_entity(Entity(sequence_id, position, position + 1, label))
                open_label = None
                open_start = -1

            last_end = position + 1

        self.open_start = open_start
        self.open_label = open_label
        self.last_end = last_end
        self._resolved_scheme = resolved
        return entities

    def finish(self, end: int | None = None) -> list[Entity]:
        """Close an entity still open at the end of the sequence."""

        if self.open_label is None:
            return []
        final_end = self.last_end if end is None else end
        entity = Entity(self.sequence_id, self.open_start, final_end, self.open_label)
        self.open_start = -1
        self.open_label = None
        return [entity]
