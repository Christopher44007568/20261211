# ctc-stream

Streaming CTC candidate-path scoring and frame alignment.

For every candidate path of every sample drawn from a **single-pass**
stream, the engine computes:

| Quantity | Definition |
| --- | --- |
| score | `log P(path \| frames)` over the full CTC lattice |
| frame derivative | `d score / d logp[t, k]` (per-frame posterior) |
| sequence norm | Frobenius norm of the derivative matrix |

## Guarantees (enforced by tests)

- **Exactness** -- matches the monolithic pure-Python reference
  (`ctc_stream/reference.py`) with max deviation `< 1e-5`
  (measured ~1e-15 over 400 randomized draws x 4 chunkings).
- **Single-pass input** -- frames and teacher/candidate paths are
  consumed exactly once; tests use guards that raise on re-iteration.
- **Edge cases** -- variable lengths, consecutive repeated symbols,
  blank tokens inside paths (never swallowed), zero-length labels and
  long tail frames (never dropped) all handled simultaneously.
- **Checkpoint / resume** -- sample-boundary checkpoints
  (`results.jsonl` + atomic `checkpoint.json`); resume truncates
  partial tail records and never duplicates, drops, or concatenates
  samples.
- **Throughput** -- >= 1.5x the per-sample reference (measured ~3x on
  realistic shapes).
- **Memory** -- auxiliary space < 1.5x the input size, via chunked
  forward checkpoints + per-chunk recomputation
  (`O(sqrt(T*S))` floats; chunk size `B* = sqrt(T*S/(2S+C))`).

## Layout

- `ctc_stream/transitions.py` -- lattice construction (blank
  interleaving, skip-transition rule)
- `ctc_stream/reference.py` -- monolithic exact reference / baseline
- `ctc_stream/engine.py` -- vectorized chunked engine + resume
- `ctc_stream/streams.py` -- stream element types
- `tests/` -- exactness, single-pass, resume, perf & memory tests

## Run

```bash
uv venv .venv && uv pip install --python .venv/bin/python numpy pytest
.venv/bin/python -m pytest          # full test suite
.venv/bin/python -m ctc_stream      # crash/resume demo
```
