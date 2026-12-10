"""Parameter-group gradient clipping with worker isolation and recovery."""

from __future__ import annotations

from ._runtime import ensure_numpy

ensure_numpy()

from .groups import GroupStepRecord, ParamGroup  # noqa: E402
from .core import (  # noqa: E402
    SerialGroupClipper,
    clip_coefficient,
    clip_group,
    process_group,
    stable_group_norm,
)
from .parallel import ProcessActorClipper, ProcessParallelClipper, ThreadGroupClipper  # noqa: E402
from .registry import NormRegistry  # noqa: E402
from .recovery import (  # noqa: E402
    DurableGroupClipper,
    InjectedFault,
    Journal,
    CheckpointStore,
)

__all__ = [
    "CheckpointStore",
    "DurableGroupClipper",
    "GroupStepRecord",
    "InjectedFault",
    "Journal",
    "NormRegistry",
    "ParamGroup",
    "ProcessActorClipper",
    "ProcessParallelClipper",
    "SerialGroupClipper",
    "ThreadGroupClipper",
    "clip_coefficient",
    "clip_group",
    "process_group",
    "stable_group_norm",
]

__version__ = "1.0.0"
