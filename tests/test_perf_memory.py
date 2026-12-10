"""Throughput >= 1.5x the per-sample reference; auxiliary memory
strictly below 1.5x the input size."""

from __future__ import annotations

import time

from ctc_stream.engine import StreamEngine
from ctc_stream.reference import process_sample
from tests.conftest import make_sample


def _workload(rng, n_samples=10, T=150, C=16, U=24, n_cand=3):
    samples = []
    for i in range(n_samples):
        teacher = rng.integers(0, C, size=U).tolist()
        cands = [teacher] + [
            rng.integers(0, C, size=U).tolist() for _ in range(n_cand - 1)
        ]
        samples.append(
            make_sample(rng, f"perf-{i}", T, C, teacher, cands, guard=False)
        )
    return samples


def test_throughput_beats_reference_by_1_5x(rng):
    t0 = time.perf_counter()
    import numpy as np

    for s in _workload(np.random.default_rng(7)):
        process_sample(s)
    ref_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    StreamEngine().run(iter(_workload(np.random.default_rng(7))))
    eng_time = time.perf_counter() - t0

    speedup = ref_time / max(eng_time, 1e-9)
    assert speedup >= 1.5, f"speedup {speedup:.2f}x < 1.5x"


def test_auxiliary_memory_below_1_5x_input(rng):
    samples = _workload(rng, n_samples=6, T=96, C=8, U=12)
    summary = StreamEngine().run(iter(samples))
    assert summary.peak_extra_ratio < 1.5, (
        f"peak auxiliary/input ratio {summary.peak_extra_ratio:.3f} >= 1.5"
    )
    assert summary.peak_extra_ratio > 0.0  # ledger actually tracked
