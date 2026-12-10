"""Shared lattice construction for CTC candidate paths.

The extended sequence interleaves blanks around every label token:
``[b, y0, b, y1, b, ...]``.  A skip transition ``s -> s + 2`` is allowed
iff the source state is not blank and does not repeat the target state.
Blank tokens inside a teacher path are meaningful: they occupy a state
and are never dropped ("swallowing blanks" is a bug, not a feature).
"""

from __future__ import annotations

from typing import Sequence


def extend_labels(labels: Sequence[int], blank: int) -> list[int]:
    """Interleave ``blank`` around every token of ``labels``."""
    ext: list[int] = [blank]
    for tok in labels:
        ext.append(tok)
        ext.append(blank)
    return ext


def skip_allowed(ext: Sequence[int], s: int, blank: int) -> bool:
    """Whether the lattice allows the transition ``s -> s + 2``."""
    if s + 2 >= len(ext):
        return False
    return ext[s] != blank and ext[s] != ext[s + 2]
