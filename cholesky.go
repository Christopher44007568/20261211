// Package cholesky computes lower-triangular Cholesky factorizations.
package cholesky

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	machineEpsilon = 2.220446049250313e-16

	// ReasonEmpty marks an empty but otherwise valid matrix.
	ReasonEmpty = "empty"
	// ReasonNonSquare marks a matrix whose dimensions do not match.
	ReasonNonSquare = "non_square"
	// ReasonRagged marks a batch item whose rows do not all have the same length.
	ReasonRagged = "ragged"
	// ReasonAsymmetric marks a matrix that is not symmetric within numerical tolerance.
	ReasonAsymmetric = "asymmetric"
	// ReasonNonPositiveDefinite marks a symmetric matrix whose Cholesky pivot is not positive.
	ReasonNonPositiveDefinite = "non_positive_definite"
)

// Result is the independent factorization state for one matrix.
type Result struct {
	OK     bool
	Reason string
	L      [][]float64
}

type batchPool struct {
	jobs    chan *batchWork
	once    sync.Once
	workers int
}

type batchWork struct {
	matrices [][][]float64
	results  []Result
	next     atomic.Int64
	wg       sync.WaitGroup
}

var sharedPool batchPool

// Factor returns L such that A = L L^T for a symmetric positive-definite matrix.
// Empty valid matrices return an empty lower factor and ReasonEmpty.
func Factor(a [][]float64) Result {
	return factorMatrix(a)
}

func factorMatrix(a [][]float64) Result {
	n, reason := validateShape(a)
	if reason != "" {
		return Result{OK: false, Reason: reason}
	}
	if n == 0 {
		return Result{OK: true, Reason: ReasonEmpty, L: make([][]float64, 0)}
	}

	aFlat, reason := copyAndCheckSymmetric(a, n)
	if reason != "" {
		return Result{OK: false, Reason: reason}
	}

	lFlat, ok := choleskyOuterProduct(aFlat, n)
	if !ok {
		return Result{OK: false, Reason: ReasonNonPositiveDefinite}
	}
	return Result{OK: true, L: asRows(lFlat, n)}
}

// FactorBatch factorizes every matrix independently and returns one Result per item.
// A nil or zero-length batch returns a non-nil empty slice and retains no prior state.
func FactorBatch(matrices [][][]float64) []Result {
	results := make([]Result, len(matrices))
	if len(matrices) == 0 {
		return results
	}

	workerCount := min(runtime.NumCPU(), len(matrices))
	if workerCount < 2 {
		for i, matrix := range matrices {
			results[i] = factorMatrix(matrix)
		}
		return results
	}

	work := batchWork{matrices: matrices, results: results}
	sharedPool.start(workerCount, &work)

	for {
		index := int(work.next.Add(1) - 1)
		if index >= len(matrices) {
			break
		}
		results[index] = factorMatrix(matrices[index])
	}
	work.wg.Wait()
	return results
}

func (p *batchPool) start(workerCount int, work *batchWork) {
	p.once.Do(func() {
		p.workers = runtime.NumCPU()
		p.jobs = make(chan *batchWork, p.workers)
		for range p.workers {
			go func() {
				for current := range p.jobs {
					p.run(current)
				}
			}()
		}
	})

	activeWorkers := min(workerCount, p.workers)
	work.wg.Add(activeWorkers)
	for range activeWorkers {
		p.jobs <- work
	}
}

func (p *batchPool) run(work *batchWork) {
	defer work.wg.Done()
	for {
		index := int(work.next.Add(1) - 1)
		if index >= len(work.matrices) {
			return
		}
		work.results[index] = factorMatrix(work.matrices[index])
	}
}

func validateShape(a [][]float64) (int, string) {
	if len(a) == 0 {
		return 0, ""
	}

	n := len(a)
	width := len(a[0])
	for _, row := range a {
		if len(row) != width {
			return n, ReasonRagged
		}
	}
	if width != n {
		return n, ReasonNonSquare
	}
	return n, ""
}

func copyAndCheckSymmetric(a [][]float64, n int) ([]float64, string) {
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			out[i*n+j] = a[i][j]
		}
		for j := i + 1; j < n; j++ {
			upper := math.Abs(a[i][j])
			lower := math.Abs(a[j][i])
			pairScale := upper
			if lower > pairScale {
				pairScale = lower
			}
			tolerance := 16.0 * float64(n) * machineEpsilon
			if pairScale > 1 {
				tolerance *= pairScale
			}
			diff := math.Abs(a[i][j] - a[j][i])
			if diff > tolerance {
				return nil, ReasonAsymmetric
			}
		}
	}
	return out, ""
}

func choleskyOuterProduct(a []float64, n int) ([]float64, bool) {
	for j := 0; j < n; j++ {
		pivot := a[j*n+j]
		if !isPositivePivot(pivot) {
			return nil, false
		}

		ljj := math.Sqrt(pivot)
		a[j*n+j] = ljj

		inverseDiagonal := 1.0 / ljj
		column := j + 1
		for i := column; i < n; i++ {
			a[i*n+j] *= inverseDiagonal
		}

		for i := column; i < n; i++ {
			lij := a[i*n+j]
			target := a[i*n+i : len(a) : len(a)]
			source := a[i*n+j : len(a) : len(a)]
			length := n - i
			k := 0
			for ; k+4 <= length; k += 4 {
				offset := k * n
				target[offset] -= source[offset] * lij
				target[offset+n] -= source[offset+n] * lij
				target[offset+2*n] -= source[offset+2*n] * lij
				target[offset+3*n] -= source[offset+3*n] * lij
			}
			for ; k < length; k++ {
				offset := k * n
				target[offset] -= source[offset] * lij
			}
		}
	}

	return a, true
}

func isPositivePivot(pivot float64) bool {
	return !math.IsNaN(pivot) && !math.IsInf(pivot, 0) && pivot > 0
}

func asRows(a []float64, n int) [][]float64 {
	rows := make([][]float64, n)
	for i := range rows {
		rows[i] = a[i*n : (i+1)*n : (i+1)*n]
	}
	return rows
}

// NaiveFactor is an intentionally straightforward implementation used by benchmarks
// and correctness comparisons. Production callers should use Factor.
func NaiveFactor(a [][]float64) Result {
	n, reason := validateShape(a)
	if reason != "" {
		return Result{OK: false, Reason: reason}
	}
	if n == 0 {
		return Result{OK: true, Reason: ReasonEmpty, L: make([][]float64, 0)}
	}

	l := make([][]float64, n)
	for i := range l {
		l[i] = make([]float64, n)
	}

	var matrixScale float64
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			matrixScale = math.Max(matrixScale, math.Abs(a[i][j]))
		}
	}
	symmetryTolerance := 16.0 * float64(n) * machineEpsilon * math.Max(1.0, matrixScale)

	for j := 0; j < n; j++ {
		for i := j; i < n; i++ {
			sum := a[i][j]
			if i != j && math.Abs(a[i][j]-a[j][i]) > symmetryTolerance {
				return Result{OK: false, Reason: ReasonAsymmetric}
			}
			for k := 0; k < j; k++ {
				sum -= l[i][k] * l[j][k]
			}

			if i == j {
				var factorScale float64
				for k := 0; k <= j; k++ {
					factorScale = math.Max(factorScale, math.Abs(l[j][k]))
				}
				pivotFloor := 16.0 * float64(n) * machineEpsilon * math.Max(1.0, factorScale*factorScale)
				if math.IsNaN(sum) || math.IsInf(sum, 0) || sum <= pivotFloor {
					return Result{OK: false, Reason: ReasonNonPositiveDefinite}
				}
				l[j][j] = math.Sqrt(sum)
			} else {
				l[i][j] = sum / l[j][j]
			}
		}
	}

	return Result{OK: true, L: l}
}
