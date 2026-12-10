"""Simulated training engine used to validate the StepScheduler.

A small linear model (y = w.x + b, MSE loss, SGD with decoupled weight
decay) is trained two ways:

  * run_reference: single machine, plain sequential sample order.
  * run_distributed: simulated workers with arbitrary (dynamic) micro-batch
    sizes; gradients are bucketed into accumulation windows strictly by
    global sample order, so floating-point summation order matches the
    reference bit-for-bit.

Both paths drive a StepScheduler, so update count, decay trigger points and
final parameters must agree exactly.
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .scheduler import Segment, StepScheduler, UpdateEvent

Sample = Tuple[Tuple[float, ...], float]


def make_dataset(n_samples: int, n_features: int, seed: int = 0) -> List[Sample]:
    """Deterministic dataset; no RNG state shared between runs."""
    data: List[Sample] = []
    for i in range(n_samples):
        x = tuple(
            math.sin(i * 0.37 + j * 1.13 + seed) + 0.1 * math.cos(i * 0.11 + j)
            for j in range(n_features)
        )
        y = math.sin(i * 0.05 + seed) + sum(x) * 0.25
        data.append((x, y))
    return data


class LinearModel:
    def __init__(self, n_features: int):
        self.w = [0.01 * (j + 1) for j in range(n_features)]
        self.b = 0.0

    def predict(self, x: Sequence[float]) -> float:
        return sum(wj * xj for wj, xj in zip(self.w, x)) + self.b

    def sample_grad(self, sample: Sample) -> Tuple[List[float], float]:
        x, y = sample
        err = self.predict(x) - y
        return [2.0 * err * xj for xj in x], 2.0 * err

    def apply_update(
        self,
        grad_w: Sequence[float],
        grad_b: float,
        lr: float,
        weight_decay: float,
    ) -> None:
        if weight_decay != 0.0:
            factor = 1.0 - lr * weight_decay
            self.w = [wj * factor for wj in self.w]
            self.b *= factor
        self.w = [wj - lr * gj for wj, gj in zip(self.w, grad_w)]
        self.b -= lr * grad_b

    def params(self) -> Tuple[float, ...]:
        return tuple(self.w) + (self.b,)


@dataclass
class TrainResult:
    updates: int
    decay_events: int
    decay_steps: List[int]
    params: Tuple[float, ...]
    events: List[UpdateEvent] = field(default_factory=list)


class _WindowAccumulator:
    """Accumulates per-sample gradients into windows in global sample order,
    applying each closed window exactly once (no merging, no skipping)."""

    def __init__(self, model: LinearModel):
        self.model = model
        self.buf_w = [0.0] * len(model.w)
        self.buf_b = 0.0
        self.buf_n = 0

    def add_sample(self, sample: Sample) -> None:
        gw, gb = self.model.sample_grad(sample)
        for j, g in enumerate(gw):
            self.buf_w[j] += g
        self.buf_b += gb
        self.buf_n += 1

    def flush(self, event: UpdateEvent) -> None:
        assert self.buf_n == event.window_samples, "window/sample mismatch"
        inv = 1.0 / self.buf_n
        self.model.apply_update(
            [g * inv for g in self.buf_w], self.buf_b * inv,
            event.lr, event.weight_decay,
        )
        self.buf_w = [0.0] * len(self.buf_w)
        self.buf_b = 0.0
        self.buf_n = 0


def _result(sched: StepScheduler, model: LinearModel, events,
            wd_schedule) -> TrainResult:
    # Decay trigger points are audited from the schedule over all committed
    # steps, so a resumed run reports the full history, not just the tail.
    return TrainResult(
        updates=sched.updates_done,
        decay_events=sched.decay_events,
        decay_steps=[s for s in range(sched.updates_done)
                     if wd_schedule(s) != 0.0],
        params=model.params(),
        events=list(events),
    )


def run_reference(
    data: List[Sample],
    n_features: int,
    accumulation_samples: int,
    lr_schedule: Callable[[int], float],
    wd_schedule: Callable[[int], float],
) -> TrainResult:
    """Single-machine reference: one micro-batch per accumulation window."""
    sched = StepScheduler(accumulation_samples, lr_schedule, wd_schedule,
                          total_samples=len(data))
    model = LinearModel(n_features)
    acc = _WindowAccumulator(model)
    events: List[UpdateEvent] = []
    mb_id = 0
    i = 0
    while i < len(data):
        take = min(accumulation_samples, len(data) - i)
        _, evs = sched.record_microbatch(mb_id, take)
        mb_id += 1
        for sample in data[i:i + take]:
            acc.add_sample(sample)
        i += take
        for e in evs:
            acc.flush(e)
            events.append(e)
    for e in sched.finalize():
        acc.flush(e)
        events.append(e)
    return _result(sched, model, events, wd_schedule)


def make_microbatch_plan(
    n_workers: int,
    worker_size: Callable[[int, int], int],
) -> Callable[[int], int]:
    """Build the global micro-batch sequence for n_workers workers.

    worker_size(worker_id, draw_index) -> size of that worker's next
    micro-batch. Workers draw round-robin (w0, w1, ..., wk-1, w0, ...), so
    worker count and per-worker dynamic sizing change the micro-batch
    sequence but never the global sample order.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")

    def plan(ordinal: int) -> int:
        worker = ordinal % n_workers
        draw = ordinal // n_workers
        return worker_size(worker, draw)

    return plan


def run_distributed(
    data: List[Sample],
    n_features: int,
    accumulation_samples: int,
    lr_schedule: Callable[[int], float],
    wd_schedule: Callable[[int], float],
    n_workers: int,
    microbatch_size: Callable[[int], int],
    crash_after_microbatches: Optional[int] = None,
    checkpoint: Optional[Dict] = None,
) -> Tuple[TrainResult, Dict, bool]:
    """Simulated distributed run.

    microbatch_size(global_mb_ordinal) -> samples in that micro-batch
    (dynamic micro-batching). Samples are consumed strictly in global order;
    worker count only changes how micro-batch sizes are drawn, never the
    order.

    Returns (result, checkpoint, finished). The checkpoint carries the
    scheduler state plus model params. On crash the run stops mid-flight;
    resuming restores params from the checkpoint and only recomputes the
    uncommitted partial window's gradients from data (never replays
    committed updates, never takes an extra step).
    """
    if checkpoint is not None:
        sched = StepScheduler.restore(checkpoint["sched"], accumulation_samples,
                                      lr_schedule, wd_schedule,
                                      total_samples=len(data))
        model = LinearModel(n_features)
        model.w = list(checkpoint["params"][:-1])
        model.b = checkpoint["params"][-1]
        i = checkpoint["next_sample"]
        mb_id = checkpoint["next_mb_id"]
        ordinal = checkpoint["ordinal"]
    else:
        sched = StepScheduler(accumulation_samples, lr_schedule, wd_schedule,
                              total_samples=len(data))
        model = LinearModel(n_features)
        i, mb_id, ordinal = 0, 0, 0
    acc = _WindowAccumulator(model)
    events: List[UpdateEvent] = []

    if checkpoint is not None:
        # Recompute only the uncommitted partial window (samples past the
        # last committed update). Deterministic in global sample order.
        committed_samples = sched.samples_seen - sched.window_fill
        for s in data[committed_samples:sched.samples_seen]:
            acc.add_sample(s)

    crashed = False
    while i < len(data):
        size = microbatch_size(ordinal)
        if size < 1:
            raise ValueError("micro-batch size must be >= 1")
        take = min(size, len(data) - i)
        segments, evs = sched.record_microbatch(mb_id, take)
        # Assign samples to windows per the scheduler's segments, flushing
        # each window exactly when its closing segment completes.
        cursor = i
        ev_iter = iter(evs)
        for seg in segments:
            for s in data[cursor:cursor + seg.count]:
                acc.add_sample(s)
            cursor += seg.count
            if seg.closes_window:
                e = next(ev_iter)
                acc.flush(e)
                events.append(e)
        i += take
        mb_id += 1
        ordinal += 1
        if (crash_after_microbatches is not None
                and ordinal >= crash_after_microbatches):
            crashed = True
            break
    finished = not crashed
    if finished:
        for e in sched.finalize():
            acc.flush(e)
            events.append(e)
    ckpt = {
        "sched": sched.checkpoint(),
        "params": model.params(),
        "next_sample": i,
        "next_mb_id": mb_id,
        "ordinal": ordinal,
    }
    return _result(sched, model, events, wd_schedule), ckpt, finished
