# Cholesky Factorization

This Go package computes lower-triangular Cholesky factors for symmetric
positive-definite matrices. It exposes `Factor` for one matrix and
`FactorBatch` for independent batch processing.

## Behavior

- Empty matrices return `OK=true`, `Reason="empty"`, and a non-nil empty factor.
- Empty batches return a non-nil empty result slice without retaining prior state.
- Asymmetric matrices return `Reason="asymmetric"`.
- Symmetric matrices with non-positive, infinite, or NaN Cholesky pivots return
  `Reason="non_positive_definite"`.
- Non-square and ragged inputs return distinct stable reasons.
- Inputs are copied before factorization, so callers' matrices are not modified.
- Transposition and simultaneous row-and-column permutation preserve the decision.

## Validation

Run the full suite, including the batch performance gate:

```bash
go test ./... -count=1
```

Run race detection separately. The race build skips only the timing gate:

```bash
go test -race ./... -count=1
```

Run the reference benchmarks:

```bash
go test -run '^$' -bench 'Benchmark(NaiveBatch|OptimizedBatch)$' -benchmem
```
