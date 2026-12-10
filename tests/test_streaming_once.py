"""Single-pass streams: frames and paths must be consumed exactly once."""

from __future__ import annotations

from ctc_stream.engine import StreamEngine


def test_streams_consumed_exactly_once(adversarial_stream):
    samples = adversarial_stream(guard=True)
    summary = StreamEngine().run(iter(samples))
    assert len(summary.results) == 6
    for rec in summary.results:  # guards would have raised already
        assert rec["paths"], rec["sample_id"]


def test_samples_not_concatenated(adversarial_stream):
    """Each sample keeps its own frames: per-sample frame counts in the
    output must match the spec exactly (no gluing across samples)."""
    samples = adversarial_stream(guard=True)
    summary = StreamEngine().run(iter(samples))
    expected_T = {
        "var-len-short": 5,
        "repeat-symbols": 12,
        "blank-in-path": 9,
        "zero-len-label": 6,
        "long-tail": 40,
        "mixed-hard": 23,
    }
    for rec in summary.results:
        for path in rec["paths"].values():
            assert len(path["deriv"]) == expected_T[rec["sample_id"]]
