package machoslice_test

import (
	"math/rand"
	"reflect"
	"testing"

	"machoslice"
)

func TestRandomCorruptBytesChunkEquivalence(t *testing.T) {
	rng := rand.New(rand.NewSource(50021))
	for caseIndex := 0; caseIndex < 300; caseIndex++ {
		size := rng.Intn(512)
		data := make([]byte, size)
		for i := range data {
			data[i] = byte(rng.Intn(256))
		}

		whole := machoslice.Parse(data)
		for seed := int64(1); seed <= 5; seed++ {
			got := parseRandomChunks(t, data, seed+int64(caseIndex*10))
			if !reflect.DeepEqual(whole, got) {
				t.Fatalf("random case %d seed %d mismatch\nwhole=%#v\nchunk=%#v", caseIndex, seed, whole, got)
			}
		}
	}
}
