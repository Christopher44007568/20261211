"""Stream element types.

``frames`` and ``teacher``/``labels`` are iterables on purpose: the
engine must consume them exactly once.  Tests wrap them in single-use
guards that raise if a second iteration is attempted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass
class Candidate:
    """One candidate path (n-best hypothesis) for a sample."""

    path_id: str
    labels: Iterable[int]


@dataclass
class Sample:
    """One training sample drawn from the input stream."""

    sample_id: str
    frames: Iterable[Sequence[float]]  # yields C log-probs per frame
    teacher: Iterable[int]
    candidates: list[Candidate] = field(default_factory=list)
