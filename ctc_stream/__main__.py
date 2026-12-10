"""Demo: stream adversarial samples, crash midway, resume, verify.

    python -m ctc_stream [checkpoint_dir]
"""

from __future__ import annotations

import sys
import tempfile

import numpy as np

from .engine import SimulatedCrash, StreamEngine
from .streams import Candidate, Sample


def build_stream(seed: int) -> list[Sample]:
    rng = np.random.default_rng(seed)
    specs = [
        ("repeats", 30, [3, 3, 3], [[3, 3, 3], [3, 3]]),
        ("blank-path", 24, [0, 2, 0], [[0, 2, 0], [2, 0]]),
        ("zero-label", 18, [], [[], [1]]),
        ("long-tail", 90, [2, 4], [[2, 4], [4, 2]]),
        ("mixed", 41, [1, 1, 0, 2, 2], [[1, 1, 0, 2, 2], []]),
    ]
    samples = []
    for sid, T, teacher, cands in specs:
        logits = rng.normal(size=(T, 8))
        m = logits.max(-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))
        samples.append(
            Sample(
                sample_id=sid,
                frames=(row for row in logp),
                teacher=iter(teacher),
                candidates=[
                    Candidate(f"{sid}/p{i}", iter(lab))
                    for i, lab in enumerate(cands)
                ],
            )
        )
    return samples


def main() -> None:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="ctc-")
    try:
        StreamEngine(checkpoint_dir=ckpt, crash_after=2).run(iter(build_stream(1)))
    except SimulatedCrash as exc:
        print(f"interrupted: {exc}; resuming from {ckpt}")
    summary = StreamEngine(checkpoint_dir=ckpt).run(iter(build_stream(1)))
    print(f"resumed: skipped={summary.skipped_from_checkpoint} "
          f"processed={summary.processed_this_run} "
          f"peak_extra_ratio={summary.peak_extra_ratio:.3f}")
    for rec in summary.results:
        for pid, path in rec["paths"].items():
            print(f"  {pid:16s} score={path['score']:+.6f} "
                  f"norm={path['norm']:.6f} frames={len(path['deriv'])}")


if __name__ == "__main__":
    main()
