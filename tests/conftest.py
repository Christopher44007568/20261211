"""Shared fixtures: adversarial sample streams and single-use guards."""

from __future__ import annotations

import numpy as np
import pytest

from ctc_stream.streams import Candidate, Sample

BLANK = 0


class OnceIterable:
    """Raises RuntimeError if iterated more than once."""

    def __init__(self, items):
        self._items = items
        self._used = False

    def __iter__(self):
        if self._used:
            raise RuntimeError("stream consumed twice")
        self._used = True
        return iter(self._items)


def log_softmax_rows(rng, T, C):
    logits = rng.normal(size=(T, C))
    m = logits.max(axis=-1, keepdims=True)
    return logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))


def make_sample(rng, sample_id, T, C, teacher, cand_labels, guard=True):
    logp = log_softmax_rows(rng, T, C)
    frames = OnceIterable([row for row in logp]) if guard else [row for row in logp]
    teach = OnceIterable(list(teacher)) if guard else list(teacher)
    cands = [
        Candidate(
            path_id=f"{sample_id}/p{i}",
            labels=OnceIterable(list(lab)) if guard else list(lab),
        )
        for i, lab in enumerate(cand_labels)
    ]
    return Sample(sample_id=sample_id, frames=frames, teacher=teach, candidates=cands)


@pytest.fixture
def rng():
    return np.random.default_rng(20261211)


@pytest.fixture
def adversarial_stream(rng):
    """All nasty cases at once: variable lengths, repeated symbols,
    blanks inside paths, zero-length labels, long tail frames."""
    C = 7
    specs = [
        ("var-len-short", 5, [1, 2], [[1, 2], [2, 1], []]),
        ("repeat-symbols", 12, [3, 3, 3], [[3, 3, 3], [3, 3], [3]]),
        ("blank-in-path", 9, [0, 2, 0], [[0, 2, 0], [2, 0], [0]]),
        ("zero-len-label", 6, [], [[], [1], [0, 0]]),
        ("long-tail", 40, [2, 4], [[2, 4], [4, 2], [2, 2, 4]]),
        ("mixed-hard", 23, [1, 1, 0, 2, 2], [[1, 1, 0, 2, 2], [1, 0, 2], []]),
    ]

    def build(guard=True):
        gen = np.random.default_rng(20261211)  # identical data per build
        return [
            make_sample(gen, sid, T, C, teacher, cands, guard=guard)
            for sid, T, teacher, cands in specs
        ]

    return build
