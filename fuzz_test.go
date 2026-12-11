package cholesky

import (
	"math/rand/v2"
	"testing"
)

func TestMixedBatchMatchesIndependentDecisions(t *testing.T) {
	rng := rand.New(rand.NewPCG(5151, 6262))
	batch := make([][][]float64, 96)

	for i := range batch {
		switch i % 5 {
		case 0:
			batch[i] = randomSPD(rng, 1+rng.IntN(80))
		case 1:
			batch[i] = [][]float64{{1, 2}, {2, 1}}
		case 2:
			batch[i] = [][]float64{{1, 2}, {3, 4}}
		case 3:
			batch[i] = [][]float64{}
		default:
			n := 1 + rng.IntN(80)
			batch[i] = randomSPD(rng, n)
		}
	}

	results := FactorBatch(batch)
	if len(results) != len(batch) {
		t.Fatalf("returned %d results for %d inputs", len(results), len(batch))
	}

	for i := range batch {
		independent := Factor(batch[i])
		if results[i].OK != independent.OK || results[i].Reason != independent.Reason {
			t.Fatalf("item %d batch decision %+v differs from single %+v", i, results[i], independent)
		}
		if results[i].OK && len(results[i].L) != len(batch[i]) {
			t.Fatalf("item %d returned %d factor rows", i, len(results[i].L))
		}
	}
}
