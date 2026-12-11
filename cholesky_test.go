package cholesky

import (
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
)

func reconstruct(l [][]float64) [][]float64 {
	n := len(l)
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			for k := 0; k <= min(i, j); k++ {
				out[i][j] += l[i][k] * l[j][k]
			}
		}
	}
	return out
}

func maxAbsDifference(a, b [][]float64) float64 {
	var diff float64
	for i := range a {
		for j := range a[i] {
			diff = math.Max(diff, math.Abs(a[i][j]-b[i][j]))
		}
	}
	return diff
}

func assertLowerTriangular(t *testing.T, l [][]float64) {
	t.Helper()
	for i := range l {
		for j := i + 1; j < len(l); j++ {
			if l[i][j] != 0 {
				t.Fatalf("upper triangle entry L[%d][%d] = %v, want 0", i, j, l[i][j])
			}
		}
	}
}

func randomSPD(rng *rand.Rand, n int) [][]float64 {
	b := make([][]float64, n)
	for i := range b {
		b[i] = make([]float64, n)
		for j := 0; j <= i; j++ {
			b[i][j] = rng.Float64() - 0.5
		}
		b[i][i] += float64(n)
	}

	a := make([][]float64, n)
	for i := range a {
		a[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			sum := 0.0
			for k := 0; k < n; k++ {
				sum += b[i][k] * b[j][k]
			}
			a[i][j] = sum
			a[j][i] = sum
		}
	}
	return a
}

func transpose(a [][]float64) [][]float64 {
	n := len(a)
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, n)
		for j := range out[i] {
			out[i][j] = a[j][i]
		}
	}
	return out
}

func permute(a [][]float64, perm []int) [][]float64 {
	n := len(a)
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, n)
		for j := range out[i] {
			out[i][j] = a[perm[i]][perm[j]]
		}
	}
	return out
}

func TestEmptyMatrixAndEmptyBatchAreIndependent(t *testing.T) {
	success := Factor([][]float64{{4}})
	if !success.OK {
		t.Fatalf("single factor failed: %s", success.Reason)
	}

	empty := Factor([][]float64{})
	if !empty.OK || empty.Reason != ReasonEmpty || len(empty.L) != 0 || empty.L == nil {
		t.Fatalf("empty matrix = %+v, want independent empty success", empty)
	}

	batch := FactorBatch(nil)
	if len(batch) != 0 || batch == nil {
		t.Fatalf("nil batch = %#v, want non-nil empty slice", batch)
	}

	batch = FactorBatch([][][]float64{})
	if len(batch) != 0 || batch == nil {
		t.Fatalf("empty batch = %#v, want non-nil empty slice", batch)
	}
}

func TestSizesAndHighAccuracyReconstruction(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 99))
	sizes := []int{1, 2, 3, 7, 15, 31, 63, 65, 129}
	for _, n := range sizes {
		a := randomSPD(rng, n)
		result := Factor(a)
		if !result.OK {
			t.Fatalf("n=%d failed: %s", n, result.Reason)
		}
		if len(result.L) != n {
			t.Fatalf("n=%d returned %d rows", n, len(result.L))
		}
		assertLowerTriangular(t, result.L)

		residual := maxAbsDifference(a, reconstruct(result.L))
		limit := 64.0 * float64(n) * float64(n) * machineEpsilon
		if residual > limit {
			t.Fatalf("n=%d reconstruction error %.3e exceeds limit %.3e", n, residual, limit)
		}
	}
}

func TestCriticalPositiveDefinite(t *testing.T) {
	critical := [][]float64{{math.Float64frombits(1)}}
	result := Factor(critical)
	if !result.OK {
		t.Fatalf("smallest normal positive value rejected with %s", result.Reason)
	}
	if residual := math.Abs(critical[0][0] - result.L[0][0]*result.L[0][0]); residual > machineEpsilon {
		t.Fatalf("critical residual %.3e", residual)
	}
}

func TestNearSymmetricRoundingIsAccepted(t *testing.T) {
	matrix := [][]float64{{4, 2 + machineEpsilon}, {2, 4}}
	result := Factor(matrix)
	if !result.OK {
		t.Fatalf("rounding-scale symmetric difference rejected with %s", result.Reason)
	}
}

func TestInvalidAndNonPositiveDefiniteReasons(t *testing.T) {
	tests := []struct {
		name   string
		matrix [][]float64
		reason string
	}{
		{
			name:   "non square",
			matrix: [][]float64{{1, 2, 3}, {4, 5, 6}},
			reason: ReasonNonSquare,
		},
		{
			name:   "ragged",
			matrix: [][]float64{{1, 2, 3}, {4, 5}, {6, 7, 9}},
			reason: ReasonRagged,
		},
		{
			name:   "asymmetric",
			matrix: [][]float64{{4, 2}, {1, 4}},
			reason: ReasonAsymmetric,
		},
		{
			name:   "negative diagonal is not masked by leading values",
			matrix: [][]float64{{25, 15, 5}, {15, 10, 6}, {5, 6, -1}},
			reason: ReasonNonPositiveDefinite,
		},
		{
			name: "tail pivot failure is detected",
			matrix: [][]float64{
				{4, 2, 2},
				{2, 5, 5},
				{2, 5, 1},
			},
			reason: ReasonNonPositiveDefinite,
		},
		{
			name:   "zero diagonal",
			matrix: [][]float64{{1, 0}, {0, 0}},
			reason: ReasonNonPositiveDefinite,
		},
		{
			name:   "not a number",
			matrix: [][]float64{{1, math.NaN()}, {math.NaN(), 1}},
			reason: ReasonNonPositiveDefinite,
		},
		{
			name:   "infinity",
			matrix: [][]float64{{math.Inf(1), 0}, {0, 1}},
			reason: ReasonNonPositiveDefinite,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := Factor(tt.matrix)
			if result.OK || result.Reason != tt.reason || result.L != nil {
				t.Fatalf("got %+v, reason want %q", result, tt.reason)
			}
		})
	}
}

func TestTransposeAndPermutationDoNotChangeDecision(t *testing.T) {
	rng := rand.New(rand.NewPCG(1001, 2002))
	matrices := [][][]float64{
		randomSPD(rng, 37),
		{
			{4, 2, 2},
			{2, 5, 5},
			{2, 5, 1},
		},
		{
			{4, 2},
			{1, 4},
		},
	}
	perm37 := []int{7, 2, 31, 0, 19, 12, 35, 24, 3, 14, 28, 9, 21, 36, 16, 5, 30, 11, 25, 1, 18, 33, 8, 22, 13, 6, 27, 17, 4, 20, 32, 10, 26, 29, 23, 15, 34}
	perm3 := []int{2, 0, 1}
	perm2 := []int{1, 0}

	for _, a := range matrices {
		base := Factor(a)
		transposed := Factor(transpose(a))
		perm := perm37
		if len(a) == 3 {
			perm = perm3
		}
		if len(a) == 2 {
			perm = perm2
		}
		rearranged := Factor(permute(a, perm))
		if transposed.OK != base.OK || transposed.Reason != base.Reason {
			t.Fatalf("transpose changed decision: base=%+v transpose=%+v", base, transposed)
		}
		if rearranged.OK != base.OK || rearranged.Reason != base.Reason {
			t.Fatalf("permutation changed decision: base=%+v permuted=%+v", base, rearranged)
		}
	}
}

func TestConsecutiveBatchesDoNotPolluteState(t *testing.T) {
	valid := [][]float64{{9, 3}, {3, 5}}
	invalid := [][]float64{{1, 2}, {2, 1}}
	asymmetric := [][]float64{{1, 2}, {3, 4}}

	first := FactorBatch([][][]float64{valid, valid, valid})
	for i, result := range first {
		if !result.OK {
			t.Fatalf("first batch item %d failed with %s", i, result.Reason)
		}
	}

	second := FactorBatch([][][]float64{invalid, valid, asymmetric})
	want := []string{ReasonNonPositiveDefinite, "", ReasonAsymmetric}
	for i := range second {
		if i == 1 {
			if !second[i].OK {
				t.Fatalf("valid item after failure rejected with %s", second[i].Reason)
			}
			continue
		}
		if second[i].OK || second[i].Reason != want[i] {
			t.Fatalf("item %d = %+v, want reason %q", i, second[i], want[i])
		}
	}

	third := FactorBatch([][][]float64{valid, invalid})
	if !third[0].OK || third[1].OK || third[1].Reason != ReasonNonPositiveDefinite {
		t.Fatalf("third batch polluted: %+v", third)
	}

	fourth := FactorBatch([][][]float64{{}, valid})
	if !fourth[0].OK || fourth[0].Reason != ReasonEmpty || len(fourth[0].L) != 0 {
		t.Fatalf("empty item in batch = %+v", fourth[0])
	}
	if !fourth[1].OK {
		t.Fatalf("valid item after empty item rejected with %s", fourth[1].Reason)
	}
}

func TestInputIsNotMutated(t *testing.T) {
	a := [][]float64{{9, 3}, {3, 5}}
	original := [][]float64{slices.Clone(a[0]), slices.Clone(a[1])}
	_ = Factor(a)
	if maxAbsDifference(a, original) != 0 {
		t.Fatalf("input mutated: %v", a)
	}
}

func TestFactorMemoryOverheadUnderOnePointTwoInputs(t *testing.T) {
	const n = 128
	rng := rand.New(rand.NewPCG(303, 404))
	matrix := randomSPD(rng, n)
	runtime.GC()

	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	result := Factor(matrix)
	var after runtime.MemStats
	runtime.ReadMemStats(&after)

	if !result.OK {
		t.Fatal(result.Reason)
	}
	inputBytes := uint64(n * n * 8)
	additionalBytes := after.TotalAlloc - before.TotalAlloc
	if float64(additionalBytes) > 1.2*float64(inputBytes) {
		t.Fatalf("additional allocation %d bytes for input %d bytes, ratio %.3f", additionalBytes, inputBytes, float64(additionalBytes)/float64(inputBytes))
	}
}
