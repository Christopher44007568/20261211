package rankingaggregator

import (
	"math/rand"
	"reflect"
	"testing"
)

func TestAggregateMatchesExactGlobalRankingAcrossInputOrders(t *testing.T) {
	responses := []ShardResult{
		{
			ShardID:         "s3",
			Generation:      7,
			TotalCandidates: 5,
			Candidates: []Candidate{
				{DocID: "d1", Score: 100},
				{DocID: "d5", Score: 95},
				{DocID: "d6", Score: 90},
			},
		},
		{
			ShardID:         "s1",
			Generation:      7,
			TotalCandidates: 5,
			Candidates: []Candidate{
				{DocID: "d2", Score: 100},
				{DocID: "d3", Score: 95},
				{DocID: "d1", Score: 99},
			},
		},
		{
			ShardID:         "s2",
			Generation:      7,
			TotalCandidates: 5,
			Candidates: []Candidate{
				{DocID: "d4", Score: 95},
				{DocID: "d2", Score: 95},
				{DocID: "d7", Score: 80},
			},
		},
	}

	expected := []RankedCandidate{
		{DocID: "d1", Score: 100, PrimarySource: "s3", Sources: []string{"s1", "s3"}},
		{DocID: "d2", Score: 100, PrimarySource: "s1", Sources: []string{"s1", "s2"}},
		{DocID: "d3", Score: 95, PrimarySource: "s1", Sources: []string{"s1"}},
	}

	permutations := [][]ShardResult{
		responses,
		{responses[2], responses[0], responses[1]},
		{responses[1], responses[2], responses[0]},
		{responses[0], responses[2], responses[1]},
	}
	for _, ordered := range permutations {
		got, err := Aggregate(AggregateRequest{
			Generation:     7,
			K:              3,
			ExpectedShards: []string{"s1", "s2", "s3"},
			Responses:      ordered,
		})
		if err != nil {
			t.Fatalf("Aggregate returned error: %v", err)
		}
		if !reflect.DeepEqual(got.Top, expected) {
			t.Fatalf("top ranking changed with input order\n got: %#v\nwant: %#v", got.Top, expected)
		}
		if got.DuplicateCandidates != 2 {
			t.Fatalf("DuplicateCandidates = %d, want 2", got.DuplicateCandidates)
		}
	}
}

func TestAggregateDeduplicatesAndAppliesStableSourceRules(t *testing.T) {
	responses := []ShardResult{
		{
			ShardID:         "s2",
			Generation:      3,
			TotalCandidates: 2,
			Candidates:      []Candidate{{DocID: "doc", Score: 10}},
		},
		{
			ShardID:         "s1",
			Generation:      3,
			TotalCandidates: 2,
			Candidates:      []Candidate{{DocID: "doc", Score: 12}, {DocID: "other", Score: 12}},
		},
	}

	got, err := Aggregate(AggregateRequest{
		Generation:     3,
		K:              2,
		ExpectedShards: []string{"s1", "s2"},
		Responses:      responses,
	})
	if err != nil {
		t.Fatalf("Aggregate returned error: %v", err)
	}

	want := []RankedCandidate{
		{DocID: "doc", Score: 12, PrimarySource: "s1", Sources: []string{"s1", "s2"}},
		{DocID: "other", Score: 12, PrimarySource: "s1", Sources: []string{"s1"}},
	}
	if !reflect.DeepEqual(got.Top, want) {
		t.Fatalf("unexpected ranking\n got: %#v\nwant: %#v", got.Top, want)
	}
}

func TestAggregateHandlesMissingStaleAndFutureShards(t *testing.T) {
	got, err := Aggregate(AggregateRequest{
		Generation: 5,
		K:          2,
		ExpectedShards: []string{
			"missing", "old", "new", "current",
		},
		Responses: []ShardResult{
			{
				ShardID:         "old",
				Generation:      4,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "stale", Score: 1000}},
			},
			{
				ShardID:         "new",
				Generation:      6,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "future", Score: 1000}},
			},
			{
				ShardID:         "current",
				Generation:      5,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "current-doc", Score: 1}},
			},
		},
	})
	if err != nil {
		t.Fatalf("Aggregate returned error: %v", err)
	}

	if !got.Partial {
		t.Fatal("Partial = false, want true")
	}
	if !reflect.DeepEqual(got.MissingShards, []string{"missing"}) {
		t.Fatalf("MissingShards = %#v", got.MissingShards)
	}
	if !reflect.DeepEqual(got.StaleShards, []string{"old"}) {
		t.Fatalf("StaleShards = %#v", got.StaleShards)
	}
	if !reflect.DeepEqual(got.FutureShards, []string{"new"}) {
		t.Fatalf("FutureShards = %#v", got.FutureShards)
	}
	if !reflect.DeepEqual(got.Top, []RankedCandidate{{
		DocID: "current-doc", Score: 1, PrimarySource: "current", Sources: []string{"current"},
	}}) {
		t.Fatalf("stale or future candidate entered ranking: %#v", got.Top)
	}
}

func TestAggregatePrefersCurrentResponseWhenStaleResponseAlsoArrives(t *testing.T) {
	got, err := Aggregate(AggregateRequest{
		Generation:     8,
		K:              1,
		ExpectedShards: []string{"s1"},
		Responses: []ShardResult{
			{
				ShardID:         "s1",
				Generation:      7,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "old", Score: 100}},
			},
			{
				ShardID:         "s1",
				Generation:      8,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "new", Score: 100}},
			},
		},
	})
	if err != nil {
		t.Fatalf("Aggregate returned error: %v", err)
	}
	if !reflect.DeepEqual(got.StaleShards, []string{}) {
		t.Fatalf("StaleShards = %#v, want empty", got.StaleShards)
	}
	if len(got.Top) != 1 || got.Top[0].DocID != "new" {
		t.Fatalf("unexpected top: %#v", got.Top)
	}
}

func TestAggregateRejectsInconsistentShardTotalCandidates(t *testing.T) {
	_, err := Aggregate(AggregateRequest{
		Generation:     8,
		K:              1,
		ExpectedShards: []string{"s1"},
		Responses: []ShardResult{
			{
				ShardID:         "s1",
				Generation:      7,
				TotalCandidates: 1,
			},
			{
				ShardID:         "s1",
				Generation:      7,
				TotalCandidates: 2,
			},
		},
	})
	if err == nil {
		t.Fatal("Aggregate accepted inconsistent shard totals")
	}
}

func TestAggregateRejectsConflictingCurrentResponses(t *testing.T) {
	_, err := Aggregate(AggregateRequest{
		Generation:     8,
		K:              1,
		ExpectedShards: []string{"s1"},
		Responses: []ShardResult{
			{
				ShardID:         "s1",
				Generation:      8,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "first", Score: 1}},
			},
			{
				ShardID:         "s1",
				Generation:      8,
				TotalCandidates: 1,
				Candidates:      []Candidate{{DocID: "second", Score: 1}},
			},
		},
	})
	if err == nil {
		t.Fatal("Aggregate accepted conflicting current-generation responses")
	}
}

func TestAggregateRejectsNegativeGeneration(t *testing.T) {
	_, err := Aggregate(AggregateRequest{
		Generation:     -1,
		K:              1,
		ExpectedShards: []string{"s1"},
	})
	if err == nil {
		t.Fatal("Aggregate accepted a negative generation")
	}
}

func TestTrafficLimitUsesCandidateRecords(t *testing.T) {
	got, err := Aggregate(AggregateRequest{
		Generation:     1,
		K:              1,
		ExpectedShards: []string{"s1", "s2"},
		Responses: []ShardResult{
			{ShardID: "s1", Generation: 1, TotalCandidates: 10, Candidates: []Candidate{{DocID: "a", Score: 1}}},
			{ShardID: "s2", Generation: 1, TotalCandidates: 10, Candidates: []Candidate{{DocID: "b", Score: 1}}},
		},
	})
	if err != nil {
		t.Fatalf("Aggregate returned error: %v", err)
	}

	if got.Traffic.SentCandidateRecords != 2 || got.Traffic.RawCandidateTotal != 20 {
		t.Fatalf("unexpected traffic counts: %#v", got.Traffic)
	}
	if got.Traffic.Factor != 0.1 || !got.Traffic.WithinLimit {
		t.Fatalf("unexpected traffic limit result: %#v", got.Traffic)
	}
}

func TestLocalShardIncludesEveryTiedBoundaryCandidate(t *testing.T) {
	shard, err := NewLocalShard("s1", 1, []Candidate{
		{DocID: "a", Score: 10},
		{DocID: "b", Score: 9},
		{DocID: "c", Score: 9},
		{DocID: "d", Score: 8},
		{DocID: "a", Score: 7},
	})
	if err != nil {
		t.Fatalf("NewLocalShard returned error: %v", err)
	}

	got := shard.TopCandidates(2)
	want := ShardResult{
		ShardID:         "s1",
		Generation:      1,
		TotalCandidates: 5,
		Candidates: []Candidate{
			{DocID: "a", Score: 10},
			{DocID: "b", Score: 9},
			{DocID: "c", Score: 9},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("TopCandidates\n got: %#v\nwant: %#v", got, want)
	}
}

func TestLocalShardRejectsOlderGeneration(t *testing.T) {
	shard, err := NewLocalShard("s1", 5, []Candidate{{DocID: "new", Score: 1}})
	if err != nil {
		t.Fatalf("NewLocalShard returned error: %v", err)
	}

	err = shard.Replace(4, []Candidate{{DocID: "old", Score: 100}})
	if err == nil {
		t.Fatal("Replace accepted an older generation")
	}

	result := shard.TopCandidates(1)
	if len(result.Candidates) != 1 || result.Candidates[0].DocID != "new" || result.Generation != 5 {
		t.Fatalf("older replacement changed shard state: %#v", result)
	}
}

func TestRandomizedAggregateMatchesBruteForceOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(20261211))

	for iteration := 0; iteration < 200; iteration++ {
		shardCount := 1 + rng.Intn(8)
		k := 1 + rng.Intn(20)
		generation := int64(1 + rng.Intn(10))
		expected := make([]string, 0, shardCount)
		responses := make([]ShardResult, 0, shardCount)
		globalScores := make(map[string]int64)
		globalSources := make(map[string]map[string]struct{})
		globalSourceScores := make(map[string]map[string]int64)

		for shardIndex := 0; shardIndex < shardCount; shardIndex++ {
			shardID := string(rune('a'+shardIndex)) + "-shard"
			expected = append(expected, shardID)
			candidateCount := rng.Intn(30)
			candidates := make([]Candidate, 0, candidateCount)
			for i := 0; i < candidateCount; i++ {
				docID := "doc-" + string(rune('a'+rng.Intn(25))) + string(rune('a'+rng.Intn(25)))
				score := int64(rng.Intn(15))
				candidates = append(candidates, Candidate{DocID: docID, Score: score})
				if existing, ok := globalScores[docID]; !ok || score > existing {
					globalScores[docID] = score
				}
				if globalSources[docID] == nil {
					globalSources[docID] = map[string]struct{}{}
				}
				globalSources[docID][shardID] = struct{}{}
				if globalSourceScores[docID] == nil {
					globalSourceScores[docID] = map[string]int64{}
				}
				globalSourceScores[docID][shardID] = maxInt64(globalSourceScores[docID][shardID], score)
			}

			responses = append(responses, ShardResult{
				ShardID:         shardID,
				Generation:      generation,
				TotalCandidates: len(candidates),
				Candidates:      candidates,
			})
		}

		rng.Shuffle(len(responses), func(i, j int) {
			responses[i], responses[j] = responses[j], responses[i]
		})
		got, err := Aggregate(AggregateRequest{
			Generation:     generation,
			K:              k,
			ExpectedShards: expected,
			Responses:      responses,
		})
		if err != nil {
			t.Fatalf("iteration %d: Aggregate returned error: %v", iteration, err)
		}

		oracle := oracleTopK(globalScores, globalSources, globalSourceScores, k)
		if !reflect.DeepEqual(got.Top, oracle) {
			t.Fatalf("iteration %d\n got: %#v\nwant: %#v", iteration, got.Top, oracle)
		}
	}
}

func oracleTopK(scores map[string]int64, sources map[string]map[string]struct{}, sourceScores map[string]map[string]int64, k int) []RankedCandidate {
	docIDs := make([]string, 0, len(scores))
	for docID := range scores {
		docIDs = append(docIDs, docID)
	}
	sortStringsByScoreThenID(docIDs, scores)
	if len(docIDs) > k {
		docIDs = docIDs[:k]
	}

	ranked := make([]RankedCandidate, 0, len(docIDs))
	for _, docID := range docIDs {
		sourceList := make([]string, 0, len(sources[docID]))
		for source := range sources[docID] {
			sourceList = append(sourceList, source)
		}
		sortStrings(sourceList)

		primary := ""
		for _, source := range sourceList {
			if sourceScores[docID][source] == scores[docID] && (primary == "" || source < primary) {
				primary = source
			}
		}

		ranked = append(ranked, RankedCandidate{
			DocID:         docID,
			Score:         scores[docID],
			PrimarySource: primary,
			Sources:       sourceList,
		})
	}
	return ranked
}

func sortStringsByScoreThenID(values []string, scores map[string]int64) {
	for i := 0; i < len(values); i++ {
		for j := i + 1; j < len(values); j++ {
			if scores[values[j]] > scores[values[i]] ||
				(scores[values[j]] == scores[values[i]] && values[j] < values[i]) {
				values[i], values[j] = values[j], values[i]
			}
		}
	}
}

func sortStrings(values []string) {
	for i := 0; i < len(values); i++ {
		for j := i + 1; j < len(values); j++ {
			if values[j] < values[i] {
				values[i], values[j] = values[j], values[i]
			}
		}
	}
}
