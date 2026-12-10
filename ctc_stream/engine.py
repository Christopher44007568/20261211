"""Vectorized streaming engine with checkpoint / resume.

Numerics match ``ctc_stream.reference`` (float64, log-space) while:

* consuming every sample's frame stream and teacher/candidate paths
  exactly once,
* bounding auxiliary memory below 1.5x the input size via chunked
  forward checkpoints + per-chunk recomputation during the backward
  sweep (input buffer and the produced derivative tensor are not
  counted as auxiliary),
* checkpointing at sample boundaries so an interrupted run resumes
  without duplicating, dropping, or concatenating samples.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .streams import Sample
from .transitions import extend_labels, skip_allowed

NEG_INF = float("-inf")


class SimulatedCrash(RuntimeError):
    """Test hook: raised to simulate a mid-run failure."""


class MemoryLedger:
    """Counts auxiliary float64 slots; input/output buffers excluded."""

    def __init__(self) -> None:
        self.current = 0
        self.peak = 0

    def alloc(self, n: int) -> None:
        self.current += n
        self.peak = max(self.peak, self.current)

    def free(self, n: int) -> None:
        self.current -= n


@dataclass
class _Lattice:
    """Precomputed lattice topology for one candidate path."""

    ext: list[int]
    idx: np.ndarray       # extended label id per state, (S,)
    skip_dst: np.ndarray  # forward: states reachable via s-2 jump
    skip_src: np.ndarray  # forward: matching sources s-2
    fwd_src: np.ndarray   # backward: states allowed to jump to s+2
    fwd_dst: np.ndarray   # backward: matching targets s+2

    @classmethod
    def build(cls, labels: list[int], blank: int) -> "_Lattice":
        ext = extend_labels(labels, blank)
        S = len(ext)
        skip_dst, fwd_src = [], []
        for s in range(S):
            if s >= 2 and skip_allowed(ext, s - 2, blank):
                skip_dst.append(s)
            if skip_allowed(ext, s, blank):
                fwd_src.append(s)
        return cls(
            ext=ext,
            idx=np.asarray(ext, dtype=np.int64),
            skip_dst=np.asarray(skip_dst, dtype=np.int64),
            skip_src=np.asarray(skip_dst, dtype=np.int64) - 2,
            fwd_src=np.asarray(fwd_src, dtype=np.int64),
            fwd_dst=np.asarray(fwd_src, dtype=np.int64) + 2,
        )


def _fwd(prev, emit_row, lat, buf):
    """alpha[t] = emit + logsumexp(alpha[t-1] shifts); one alloc."""
    buf[0] = NEG_INF
    buf[1:] = prev[:-1]
    np.logaddexp(prev, buf, out=buf)
    if lat.skip_dst.size:
        buf[lat.skip_dst] = np.logaddexp(buf[lat.skip_dst], prev[lat.skip_src])
    return emit_row + buf


def _bwd(nxt, emit_next, lat, buf, tmp):
    """beta[t] from beta[t+1]; ``emit_next`` is the row at t+1."""
    np.add(emit_next, nxt, out=tmp)
    buf[-1] = NEG_INF
    buf[:-1] = tmp[1:]
    np.logaddexp(tmp, buf, out=buf)
    if lat.fwd_src.size:
        buf[lat.fwd_src] = np.logaddexp(buf[lat.fwd_src], tmp[lat.fwd_dst])
    return buf.copy()


def _initial_alpha(emit0, S):
    row = np.full(S, NEG_INF)
    row[0] = emit0[0]
    if S > 1:
        row[1] = emit0[1]
    return row


def _terminal_beta(S):
    row = np.full(S, NEG_INF)
    row[S - 1] = 0.0
    if S > 1:
        row[S - 2] = 0.0
    return row


def candidate_stats_chunked(logp, labels, blank, ledger, chunk_size=None):
    """Chunked forward/backward; matches reference.candidate_stats.

    Auxiliary space is O(sqrt(T) * (S + C)): alpha rows are checkpointed
    at chunk boundaries and recomputed inside each chunk during the
    backward sweep, instead of keeping the full T x S lattice.
    """
    T, C = logp.shape
    lat = _Lattice.build(labels, blank)
    S = lat.idx.shape[0]
    # Optimal chunk size: minimizes (T/B)*S checkpoints + B*(2S+C) chunk
    # buffers -> B* = sqrt(T*S / (2S + C)).
    B = chunk_size or max(1, min(T, round(math.sqrt(T * S / (2 * S + C)))))
    bounds = [(t0, min(t0 + B, T)) for t0 in range(0, T, B)]

    ledger.alloc(6 * S + S * C)  # working rows, take buffers, scatter mat
    buf = np.empty(S)
    tmp = np.empty(S)
    erow = np.empty(S)
    erow2 = np.empty(S)
    scatter = np.zeros((S, C))
    scatter[np.arange(S), lat.idx] = 1.0

    ckpts = []
    row = _initial_alpha(logp[0].take(lat.idx, out=erow), S)
    for ci, (t0, t1) in enumerate(bounds):
        if ci > 0:
            row = _fwd(row, logp[t0].take(lat.idx, out=erow), lat, buf)
        for t in range(t0 + 1, t1):
            row = _fwd(row, logp[t].take(lat.idx, out=erow), lat, buf)
        ckpts.append(row)  # row is already a fresh array
        ledger.alloc(S)

    last = ckpts[-1]
    ll = last[S - 1] if S == 1 else np.logaddexp(last[S - 1], last[S - 2])

    deriv = np.zeros((T, C), dtype=np.float64)  # output, not auxiliary
    beta_next = None
    for ci in range(len(bounds) - 1, -1, -1):
        t0, t1 = bounds[ci]
        n_c = t1 - t0
        ledger.alloc(2 * n_c * S + n_c * C)
        alpha_rows = np.empty((n_c, S))
        row = _initial_alpha(
            logp[t0].take(lat.idx, out=erow), S
        ) if ci == 0 else _fwd(
            ckpts[ci - 1], logp[t0].take(lat.idx, out=erow), lat, buf
        )
        alpha_rows[0] = row
        for t in range(t0 + 1, t1):
            row = _fwd(row, logp[t].take(lat.idx, out=erow), lat, buf)
            alpha_rows[t - t0] = row

        beta_rows = np.empty((n_c, S))
        beta = _terminal_beta(S) if beta_next is None else _bwd(
            beta_next, logp[t1].take(lat.idx, out=erow2), lat, buf, tmp
        )
        beta_rows[-1] = beta
        for t in range(t1 - 2, t0 - 1, -1):
            beta = _bwd(
                beta, logp[t + 1].take(lat.idx, out=erow2), lat, buf, tmp
            )
            beta_rows[t - t0] = beta
        beta_next = beta_rows[0]

        post = np.exp(alpha_rows + beta_rows - ll)  # (n_c, S), vectorized
        deriv[t0:t1] = post @ scatter  # gather states into classes
        ledger.free(2 * n_c * S + n_c * C)

    ledger.free(6 * S + S * C + S * len(ckpts))
    norm = float(np.sqrt((deriv * deriv).sum()))
    return float(ll), deriv, norm


@dataclass
class RunSummary:
    """Outcome of one engine run (possibly a resumed one)."""

    results: list = field(default_factory=list)
    processed_this_run: int = 0
    skipped_from_checkpoint: int = 0
    peak_extra_ratio: float = 0.0


class StreamEngine:
    """Consumes a single-pass sample stream; supports resume.

    Checkpoint protocol (sample boundaries only):
      * each finished sample is appended to ``results.jsonl`` and
        fsynced, then ``checkpoint.json`` is atomically updated;
      * on resume the results file is truncated to the checkpointed
        count (dropping any partial record) and exactly that many
        samples are skipped in the fresh stream -- frames of skipped
        samples are never touched, and no two samples are ever glued
        into one buffer.
    """

    RESULTS = "results.jsonl"
    CKPT = "checkpoint.json"

    def __init__(self, blank=0, checkpoint_dir=None, chunk_size=None,
                 crash_after=None, crash_mid_sample=False):
        self.blank = blank
        self.checkpoint_dir = checkpoint_dir
        self.chunk_size = chunk_size
        self.crash_after = crash_after
        self.crash_mid_sample = crash_mid_sample

    def _paths(self):
        assert self.checkpoint_dir is not None
        return (
            os.path.join(self.checkpoint_dir, self.RESULTS),
            os.path.join(self.checkpoint_dir, self.CKPT),
        )

    def _load_checkpoint(self):
        results_path, ckpt_path = self._paths()
        completed = 0
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as fh:
                completed = int(json.load(fh)["completed"])
        records = []
        if os.path.exists(results_path):
            with open(results_path) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        if len(records) > completed:
            records = records[:completed]  # drop partial tail record
            with open(results_path, "w") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return completed, records

    def _commit_sample(self, record, completed):
        results_path, ckpt_path = self._paths()
        with open(results_path, "a") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"completed": completed}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, ckpt_path)

    def run(self, samples: Iterable[Sample]) -> RunSummary:
        summary = RunSummary()
        start = 0
        if self.checkpoint_dir is not None:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            start, records = self._load_checkpoint()
            summary.results.extend(records)
            summary.skipped_from_checkpoint = start

        it = iter(samples)
        for _ in range(start):  # skip whole samples; never touch frames
            next(it)

        done = start
        for sample in it:
            if (
                self.crash_after is not None
                and not self.crash_mid_sample
                and summary.processed_this_run >= self.crash_after
            ):
                raise SimulatedCrash(f"crash before sample {done}")
            result = self._process_sample(sample, summary)
            if (
                self.crash_after is not None
                and self.crash_mid_sample
                and summary.processed_this_run >= self.crash_after
            ):
                self._write_partial_record(sample)  # half-written tail
                raise SimulatedCrash(f"crash inside sample {done}")
            summary.results.append(result)
            done += 1
            summary.processed_this_run += 1
            if self.checkpoint_dir is not None:
                self._commit_sample(result, done)
        return summary

    def _write_partial_record(self, sample):
        if self.checkpoint_dir is None:
            return
        results_path, _ = self._paths()
        with open(results_path, "a") as fh:
            fh.write(json.dumps({"sample_id": sample.sample_id, "partial": True}))
            fh.flush()
            os.fsync(fh.fileno())

    def _process_sample(self, sample, summary):
        frames = [np.asarray(f, dtype=np.float64) for f in sample.frames]
        logp = np.stack(frames) if frames else np.zeros((0, 0))
        teacher = list(sample.teacher)
        record = {"sample_id": sample.sample_id, "teacher": teacher, "paths": {}}
        for cand in sample.candidates:
            labels = list(cand.labels)
            ledger = MemoryLedger()
            score, deriv, norm = candidate_stats_chunked(
                logp, labels, self.blank, ledger, self.chunk_size
            )
            ratio = ledger.peak / max(1, logp.size)
            summary.peak_extra_ratio = max(summary.peak_extra_ratio, ratio)
            record["paths"][cand.path_id] = {
                "labels": labels,
                "score": score,
                "norm": norm,
                "deriv": deriv.tolist(),
            }
        return record
