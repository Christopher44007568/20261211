"""Scores, per-frame derivatives and sequence norms must match the
monolithic reference ("whole-machine exact values") within 1e-5."""

from __future__ import annotations

import numpy as np

from ctc_stream.engine import StreamEngine
from ctc_stream.reference import process_sample

TOL = 1e-5


def _assert_close(a, b, path):
    assert abs(a - b) < TOL, f"{path}: {a} vs {b}"


def test_engine_matches_reference(adversarial_stream):
    samples = adversarial_stream(guard=True)
    summary = StreamEngine().run(iter(samples))

    ref_samples = adversarial_stream(guard=False)
    refs = {s.sample_id: process_sample(s) for s in ref_samples}

    assert [r["sample_id"] for r in summary.results] == list(refs)
    for rec in summary.results:
        ref = refs[rec["sample_id"]]
        assert set(rec["paths"]) == set(ref["paths"])
        for pid, got in rec["paths"].items():
            want = ref["paths"][pid]
            base = f"{rec['sample_id']}:{pid}"
            _assert_close(got["score"], want["score"], base + ".score")
            _assert_close(got["norm"], want["norm"], base + ".norm")
            got_d = np.asarray(got["deriv"])
            want_d = np.asarray(want["deriv"])
            assert got_d.shape == want_d.shape, base + ".deriv.shape"
            dev = float(np.abs(got_d - want_d).max()) if got_d.size else 0.0
            assert dev < TOL, f"{base}.deriv max deviation {dev}"


def test_tail_frames_change_score(rng):
    """A long trailing segment must contribute (dropped tails fail)."""
    from tests.conftest import make_sample

    s_short = make_sample(rng, "t", 4, 5, [1], [[1]], guard=False)
    s_long = make_sample(rng, "t", 60, 5, [1], [[1]], guard=False)
    r_short = process_sample(s_short)["paths"]["t/p0"]
    r_long = process_sample(s_long)["paths"]["t/p0"]
    assert r_short["score"] != r_long["score"]
    assert len(r_long["deriv"]) == 60  # one derivative row per frame


def test_blank_tokens_are_not_swallowed(rng):
    """Blank tokens inside a path are meaningful states."""
    from tests.conftest import make_sample

    s_blank = make_sample(rng, "b", 8, 5, [0, 1], [[0, 1]], guard=False)
    s_plain = make_sample(rng, "b", 8, 5, [1], [[1]], guard=False)
    r_blank = process_sample(s_blank)["paths"]["b/p0"]
    r_plain = process_sample(s_plain)["paths"]["b/p0"]
    assert r_blank["score"] != r_plain["score"]
