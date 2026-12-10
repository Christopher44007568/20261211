"""Streaming CTC candidate-path scoring and frame alignment.

Computes, for every candidate path of every sample drawn from a
single-pass stream:

* score            -- log P(path | frames) under the CTC lattice
* frame derivative -- d score / d logp[t, k] for every frame/symbol
* sequence norm    -- Frobenius norm of the frame-derivative matrix

The engine matches the monolithic reference to < 1e-5 while consuming
input frames and teacher paths exactly once, supporting checkpoint /
resume without gluing or duplicating samples, and keeping auxiliary
memory below 1.5x the input size.
"""

from .streams import Sample, Candidate
from .engine import StreamEngine, RunSummary
from .reference import process_sample as reference_process_sample

__all__ = [
    "Sample",
    "Candidate",
    "StreamEngine",
    "RunSummary",
    "reference_process_sample",
]
