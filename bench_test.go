package cholesky

import (
	"math/rand/v2"
	"slices"
	"testing"
	"time"
)

func makeBenchmarkBatch(batchSize, n int) [][][]float64 {
	rng := rand.New(rand.NewPCG(77, 88))
	batch := make([][][]float64, batchSize)
	for i := range batch {
		batch[i] = randomSPD(rng, n)
	}
	return batch
}

func BenchmarkNaiveBatch(b *testing.B) {
	batch := makeBenchmarkBatch(32, 96)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		for _, matrix := range batch {
			result := NaiveFactor(matrix)
			if !result.OK {
				b.Fatal(result.Reason)
			}
		}
	}
}

func BenchmarkOptimizedBatch(b *testing.B) {
	batch := makeBenchmarkBatch(32, 96)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		results := FactorBatch(batch)
		for _, result := range results {
			if !result.OK {
				b.Fatal(result.Reason)
			}
		}
	}
}

func BenchmarkOptimizedBatchSingleWorker(b *testing.B) {
	batch := makeBenchmarkBatch(32, 96)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		for _, matrix := range batch {
			result := Factor(matrix)
			if !result.OK {
				b.Fatal(result.Reason)
			}
		}
	}
}

func BenchmarkOptimizedMemoryRatio(b *testing.B) {
	batch := makeBenchmarkBatch(16, 96)

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		results := FactorBatch(batch)
		if len(results) != len(batch) {
			b.Fatal("missing batch results")
		}
	}
}

func TestBatchIsAtLeastFiveTimesFasterThanNaive(t *testing.T) {
	if testing.Short() || raceDetectorEnabled {
		t.Skip("performance gate skipped under short mode or the race detector")
	}

	batch := makeBenchmarkBatch(32, 96)
	measure := func(fn func()) time.Duration {
		const runs = 15
		for range 5 {
			fn()
		}
		times := make([]time.Duration, runs)
		for i := range times {
			start := time.Now()
			fn()
			times[i] = time.Since(start)
		}
		slices.Sort(times)
		return times[runs/4]
	}

	naive := measure(func() {
		for _, matrix := range batch {
			if result := NaiveFactor(matrix); !result.OK {
				t.Fatal(result.Reason)
			}
		}
	})
	optimized := measure(func() {
		for _, result := range FactorBatch(batch) {
			if !result.OK {
				t.Fatal(result.Reason)
			}
		}
	})

	if optimized*5 >= naive {
		t.Fatalf("optimized %v is less than 5x faster than naive %v", optimized, naive)
	}
	t.Logf("naive=%v optimized=%v speedup=%.2fx", naive, optimized, float64(naive)/float64(optimized))
}
