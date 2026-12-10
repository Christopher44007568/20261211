"""Typed failures for the sharded distillation trainer."""

from __future__ import annotations


class DistillShardError(RuntimeError):
    """Base class for all distillation pipeline errors."""


class IdentityError(DistillShardError):
    """Raised when sample or teacher identities are ambiguous or mismatched."""


class TeacherShardError(DistillShardError):
    """Raised for malformed or inconsistent teacher shards."""


class UnconfirmedTeacherError(TeacherShardError):
    """Raised when a batch needs a teacher output that is not confirmed."""

    def __init__(self, missing_ids: list[str], pending_ids: list[str] | None = None):
        self.missing_ids = list(missing_ids)
        self.pending_ids = list(pending_ids or [])
        details = ", ".join(self.missing_ids[:8])
        if len(self.missing_ids) > 8:
            details += f", ... ({len(self.missing_ids)} total)"
        super().__init__(
            "Teacher outputs are not confirmed for samples: "
            f"{details}. Pending samples: {', '.join(self.pending_ids[:8]) or 'none'}."
        )


class CheckpointError(DistillShardError):
    """Raised when a checkpoint is incomplete or cannot be restored."""


class NumericalParityError(DistillShardError):
    """Raised when an optimized path diverges from the float64 oracle."""

