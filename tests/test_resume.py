"""Checkpoint/resume: interrupted runs must produce results identical
to an uninterrupted run -- no duplicates, no gaps, no glued samples."""

from __future__ import annotations

import pytest

from ctc_stream.engine import SimulatedCrash, StreamEngine


def _run_to_completion(adversarial_stream, ckpt_dir, crash_after, mid):
    """Run, crash, resume (possibly several times) until done."""
    final = None
    for attempt in range(8):
        engine = StreamEngine(
            checkpoint_dir=str(ckpt_dir),
            crash_after=crash_after if attempt == 0 else None,
            crash_mid_sample=mid,
        )
        try:
            final = engine.run(iter(adversarial_stream(guard=True)))
            break
        except SimulatedCrash:
            continue
    assert final is not None
    return final


@pytest.mark.parametrize("crash_after", [0, 2, 5])
@pytest.mark.parametrize("mid", [False, True])
def test_resume_matches_one_shot(adversarial_stream, tmp_path, crash_after, mid):
    one_shot = StreamEngine().run(iter(adversarial_stream(guard=True)))
    resumed = _run_to_completion(
        adversarial_stream, tmp_path / "ckpt", crash_after, mid
    )
    assert resumed.results == one_shot.results


def test_no_duplicate_paths_across_resume(adversarial_stream, tmp_path):
    _run_to_completion(adversarial_stream, tmp_path / "ckpt", 3, mid=False)
    # Second pass over the same checkpoint dir must be a no-op.
    again = StreamEngine(checkpoint_dir=str(tmp_path / "ckpt")).run(
        iter(adversarial_stream(guard=True))
    )
    ids = [r["sample_id"] for r in again.results]
    assert len(ids) == len(set(ids)) == 6
    assert again.processed_this_run == 0


def test_partial_record_truncated_on_resume(adversarial_stream, tmp_path):
    """A half-written tail record (mid-sample crash) is discarded."""
    resumed = _run_to_completion(adversarial_stream, tmp_path / "ckpt", 2, mid=True)
    ids = [r["sample_id"] for r in resumed.results]
    assert len(ids) == len(set(ids)) == 6
    one_shot = StreamEngine().run(iter(adversarial_stream(guard=True)))
    assert resumed.results == one_shot.results
