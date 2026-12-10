package rankingaggregator

import (
	"fmt"
	"math/rand"
	"testing"
)

func BenchmarkAggregate16Shards10000RawCandidates(b *testing.B) {
	rng := rand.New(rand.NewSource(99))
	shards := make([]*LocalShard, 0, 16)
	responses := make([]ShardResult, 0, 16)
	expected := make([]string, 0, 16)
	for shardIndex := 0; shardIndex < 16; shardIndex++ {
		shardID := fmt.Sprintf("shard-%02d", shardIndex)
		expected = append(expected, shardID)
		candidates := make([]Candidate, 625)
		for i := range candidates {
			candidates[i] = Candidate{
				DocID: fmt.Sprintf("doc-%05d", rng.Intn(10000)),
				Score: int64(rng.Intn(1000)),
			}
		}
		shard, err := NewLocalShard(shardID, 1, candidates)
		if err != nil {
			b.Fatalf("NewLocalShard returned error: %v", err)
		}
		shards = append(shards, shard)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		responses = responses[:0]
		for shardIndex := range shards {
			responses = append(responses, shards[shardIndex].TopCandidates(100))
		}
		result, err := Aggregate(AggregateRequest{
			Generation:     1,
			K:              100,
			ExpectedShards: expected,
			Responses:      responses,
		})
		if err != nil {
			b.Fatalf("Aggregate returned error: %v", err)
		}
		if len(result.Top) != 100 {
			b.Fatalf("top length = %d, want 100", len(result.Top))
		}
		if !result.Traffic.WithinLimit {
			b.Fatalf("traffic exceeded limit: %#v", result.Traffic)
		}
	}
}

func BenchmarkLocalShardTopCandidates(b *testing.B) {
	rng := rand.New(rand.NewSource(101))
	candidates := make([]Candidate, 10000)
	for i := range candidates {
		candidates[i] = Candidate{
			DocID: fmt.Sprintf("doc-%05d", i),
			Score: int64(rng.Intn(1000)),
		}
	}
	shard, err := NewLocalShard("benchmark-shard", 1, candidates)
	if err != nil {
		b.Fatalf("NewLocalShard returned error: %v", err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result := shard.TopCandidates(100)
		if len(result.Candidates) == 0 {
			b.Fatal("TopCandidates returned no candidates")
		}
	}
}
