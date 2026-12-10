"""Deterministic training-step scheduler.

Unifies learning-rate, weight-decay and gradient-accumulation boundaries on a
single global sample counter, so the number of parameter updates, the decay
trigger points and the resulting parameters are invariant to worker count and
micro-batch sizing (including dynamic micro-batches).

Guarantees:
  * Update boundaries depend only on the global consumed-sample count.
  * Trailing partial accumulation windows are flushed as their own update
    (never merged into the previous window, never skipped).
  * Micro-batches carry monotonic ids; replayed ids are ignored, so repeated
    restore of the same checkpoint can never replay or add an extra step.
  * State is a fixed-size dict of scalars; checkpoint/restore is O(1).
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

STATE_KEYS = (
    "samples_seen",
    "updates_done",
    "window_fill",
    "last_mb_id",
    "decay_events",
    "cancelled",
    "finalized",
)


@dataclass(frozen=True)
class Segment:
    """Portion of a micro-batch assigned to one accumulation window."""

    window_index: int
    count: int
    closes_window: bool


@dataclass(frozen=True)
class UpdateEvent:
    """Emitted exactly once per closed accumulation window."""

    step_index: int
    lr: float
    weight_decay: float
    window_start_sample: int
    window_samples: int
    partial: bool


class SchedulerError(Exception):
    pass


class StepScheduler:
    def __init__(
        self,
        accumulation_samples: int,
        lr_schedule: Callable[[int], float],
        wd_schedule: Callable[[int], float],
        total_samples: Optional[int] = None,
    ):
        if accumulation_samples < 1:
            raise ValueError("accumulation_samples must be >= 1")
        self.accumulation_samples = accumulation_samples
        self.lr_schedule = lr_schedule
        self.wd_schedule = wd_schedule
        self.total_samples = total_samples
        self.samples_seen = 0
        self.updates_done = 0
        self.window_fill = 0
        self.last_mb_id = -1
        self.decay_events = 0
        self.cancelled = False
        self.finalized = False

    def record_microbatch(
        self, mb_id: int, n_samples: int
    ) -> Tuple[List[Segment], List[UpdateEvent]]:
        """Register one completed micro-batch; return window segments and any
        update events triggered. O(1) per call when n_samples <= accumulation.

        Replayed micro-batches (mb_id <= last committed id) are ignored so a
        restored run cannot double-count samples or replay updates.
        """
        if self.cancelled:
            raise SchedulerError("scheduler is cancelled")
        if self.finalized:
            raise SchedulerError("scheduler is finalized")
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        if mb_id <= self.last_mb_id:
            return [], []  # idempotent replay: no state change, no extra step
        self.last_mb_id = mb_id

        segments: List[Segment] = []
        events: List[UpdateEvent] = []
        remaining = n_samples
        while remaining > 0:
            capacity = self.accumulation_samples - self.window_fill
            take = min(capacity, remaining)
            self.window_fill += take
            self.samples_seen += take
            remaining -= take
            closes = self.window_fill == self.accumulation_samples
            segments.append(
                Segment(
                    window_index=self.updates_done,
                    count=take,
                    closes_window=closes,
                )
            )
            if closes:
                events.append(self._emit_update(partial=False))
        return segments, events

    def finalize(self) -> List[UpdateEvent]:
        """Flush a trailing partial window as its own update. Idempotent."""
        if self.cancelled:
            raise SchedulerError("scheduler is cancelled")
        if self.finalized:
            return []
        self.finalized = True
        if self.window_fill > 0:
            return [self._emit_update(partial=True)]
        return []

    def cancel(self) -> None:
        """Stop scheduling. No further updates are emitted; the checkpoint
        remains consistent and restorable."""
        self.cancelled = True

    def _emit_update(self, partial: bool) -> UpdateEvent:
        step = self.updates_done
        lr = float(self.lr_schedule(step))
        wd = float(self.wd_schedule(step))
        event = UpdateEvent(
            step_index=step,
            lr=lr,
            weight_decay=wd,
            window_start_sample=self.samples_seen - self.window_fill,
            window_samples=self.window_fill,
            partial=partial,
        )
        self.updates_done += 1
        self.window_fill = 0
        if wd != 0.0:
            self.decay_events += 1
        return event

    def checkpoint(self) -> Dict[str, int]:
        """Fixed-size snapshot (7 scalar fields regardless of progress)."""
        return {key: getattr(self, key) for key in STATE_KEYS}

    @classmethod
    def restore(
        cls,
        state: Dict[str, int],
        accumulation_samples: int,
        lr_schedule: Callable[[int], float],
        wd_schedule: Callable[[int], float],
        total_samples: Optional[int] = None,
    ) -> "StepScheduler":
        sched = cls(accumulation_samples, lr_schedule, wd_schedule, total_samples)
        for key in STATE_KEYS:
            if key not in state:
                raise SchedulerError(f"checkpoint missing field: {key}")
            setattr(sched, key, state[key])
        return sched
