"""Seeded randomized parity: engine vs reference over 400 draws,
each under 4 different chunkings (including degenerate B=1)."""

from __future__ import annotations

import numpy as np

from ctc_stream.engine import MemoryLedger, candidate_stats_chunked
from ctc_stream.reference import candidate_stats

TOL = 1e-5


def test_randomized_parity():
    rng = np.random.default_rng(123)
    worst = 0.0
    for _ in range(400):
        C = int(rng.integers(2, 10))
        T = int(rng.integers(1, 80))
        U = int(rng.integers(0, max(1, T // 2 + 1)))
        logits = rng.normal(size=(T, C))
        m = logits.max(-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))
        labels = [int(rng.integers(0, C)) for _ in range(U)]
        s1, d1, n1 = candidate_stats(logp.tolist(), labels, 0, C)
        d1 = np.asarray(d1)
        for cs in (None, 1, 3, 7):
            s2, d2, n2 = candidate_stats_chunked(
                logp, labels, 0, MemoryLedger(), cs
            )
            dev = max(abs(s1 - s2), abs(n1 - n2), float(np.abs(d1 - d2).max()))
            worst = max(worst, dev)
            assert dev < TOL, (T, U, C, cs, labels, dev)
    assert worst > 0.0  # sanity: deviations were actually measured
