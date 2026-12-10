package rankingaggregator

import (
	"errors"
	"fmt"
	"sort"
)

type mergedCandidate struct {
	candidate RankedCandidate
	sources   map[string]int64
}

// Aggregate merges shard results for one generation. It is safe for concurrent
// use because it owns no mutable state.
func Aggregate(req AggregateRequest) (*AggregateResult, error) {
	if req.K <= 0 {
		return nil, errors.New("k must be positive")
	}
	if len(req.ExpectedShards) == 0 {
		return nil, errors.New("expected shards must not be empty")
	}
	if req.Generation < 0 {
		return nil, errors.New("generation must not be negative")
	}

	expectedSet := make(map[string]struct{}, len(req.ExpectedShards))
	for _, shardID := range req.ExpectedShards {
		if shardID == "" {
			return nil, errors.New("expected shard id must not be empty")
		}
		if _, exists := expectedSet[shardID]; exists {
			return nil, fmt.Errorf("duplicate expected shard %q", shardID)
		}
		expectedSet[shardID] = struct{}{}
	}

	currentResults := make(map[string]ShardResult, len(req.ExpectedShards))
	totalByShard := make(map[string]int, len(req.ExpectedShards))
	accountedShards := make(map[string]struct{}, len(req.ExpectedShards))
	staleShards := make(map[string]struct{})
	futureShards := make(map[string]struct{})
	result := &AggregateResult{
		Generation:     req.Generation,
		Top:            []RankedCandidate{},
		ReceivedShards: []string{},
		MissingShards:  []string{},
		StaleShards:    []string{},
		FutureShards:   []string{},
	}

	sentRecords := 0
	for _, response := range req.Responses {
		if response.ShardID == "" {
			return nil, errors.New("response shard id must not be empty")
		}
		if _, expected := expectedSet[response.ShardID]; !expected {
			return nil, fmt.Errorf("unexpected shard %q", response.ShardID)
		}
		if response.TotalCandidates < 0 || response.TotalCandidates < len(response.Candidates) {
			return nil, fmt.Errorf("shard %q has invalid total candidate count", response.ShardID)
		}
		for _, candidate := range response.Candidates {
			if candidate.DocID == "" {
				return nil, fmt.Errorf("shard %q contains an empty document id", response.ShardID)
			}
		}

		sentRecords += len(response.Candidates)
		if _, recorded := accountedShards[response.ShardID]; !recorded {
			accountedShards[response.ShardID] = struct{}{}
			totalByShard[response.ShardID] = response.TotalCandidates
		} else if totalByShard[response.ShardID] != response.TotalCandidates {
			return nil, fmt.Errorf("shard %q reported inconsistent total candidate counts", response.ShardID)
		}

		switch {
		case response.Generation < req.Generation:
			staleShards[response.ShardID] = struct{}{}
			continue
		case response.Generation > req.Generation:
			futureShards[response.ShardID] = struct{}{}
			continue
		}
		delete(staleShards, response.ShardID)
		delete(futureShards, response.ShardID)

		if previous, duplicated := currentResults[response.ShardID]; duplicated {
			if !sameShardResult(previous, response) {
				return nil, fmt.Errorf("conflicting current-generation responses from shard %q", response.ShardID)
			}
			continue
		}
		currentResults[response.ShardID] = response
	}

	entries := make(map[string]*mergedCandidate)
	shardIDs := make([]string, 0, len(currentResults))
	for shardID := range currentResults {
		shardIDs = append(shardIDs, shardID)
	}
	sort.Strings(shardIDs)

	for _, shardID := range shardIDs {
		response := currentResults[shardID]
		result.ReceivedShards = append(result.ReceivedShards, shardID)
		for _, candidate := range response.Candidates {
			entry, exists := entries[candidate.DocID]
			if !exists {
				entries[candidate.DocID] = &mergedCandidate{
					candidate: RankedCandidate{
						DocID:         candidate.DocID,
						Score:         candidate.Score,
						PrimarySource: shardID,
						Sources:       []string{},
					},
					sources: map[string]int64{shardID: candidate.Score},
				}
				continue
			}

			result.DuplicateCandidates++
			entry.sources[shardID] = maxInt64(entry.sources[shardID], candidate.Score)
			if candidate.Score > entry.candidate.Score {
				entry.candidate.Score = candidate.Score
			}
		}
	}

	for _, shardID := range req.ExpectedShards {
		if _, ok := accountedShards[shardID]; !ok {
			result.MissingShards = append(result.MissingShards, shardID)
		}
	}
	for shardID := range staleShards {
		result.StaleShards = append(result.StaleShards, shardID)
	}
	for shardID := range futureShards {
		result.FutureShards = append(result.FutureShards, shardID)
	}
	sort.Strings(result.MissingShards)
	sort.Strings(result.StaleShards)
	sort.Strings(result.FutureShards)

	merged := make([]RankedCandidate, 0, len(entries))
	for _, entry := range entries {
		sources := make([]string, 0, len(entry.sources))
		primarySource := ""
		for source, sourceScore := range entry.sources {
			if sourceScore == entry.candidate.Score && (primarySource == "" || source < primarySource) {
				primarySource = source
			}
			sources = append(sources, source)
		}
		sort.Strings(sources)
		entry.candidate.PrimarySource = primarySource
		entry.candidate.Sources = sources
		merged = append(merged, entry.candidate)
	}
	sort.Slice(merged, func(i, j int) bool {
		if merged[i].Score != merged[j].Score {
			return merged[i].Score > merged[j].Score
		}
		return merged[i].DocID < merged[j].DocID
	})

	if len(merged) > req.K {
		merged = merged[:req.K]
	}
	result.Top = merged
	result.Partial = len(result.MissingShards) > 0 || len(result.StaleShards) > 0 || len(result.FutureShards) > 0

	rawTotal := 0
	for _, total := range totalByShard {
		rawTotal += total
	}
	result.Traffic = TrafficStats{
		SentCandidateRecords: sentRecords,
		RawCandidateTotal:    rawTotal,
		UniqueCandidateTotal: len(entries),
		Factor:               trafficFactor(sentRecords, rawTotal),
		WithinLimit:          withinTrafficLimit(sentRecords, rawTotal),
	}

	return result, nil
}

func maxInt64(left, right int64) int64 {
	if left > right {
		return left
	}
	return right
}

func sameShardResult(left, right ShardResult) bool {
	if left.ShardID != right.ShardID ||
		left.Generation != right.Generation ||
		left.TotalCandidates != right.TotalCandidates ||
		len(left.Candidates) != len(right.Candidates) {
		return false
	}

	leftCandidates := append([]Candidate(nil), left.Candidates...)
	rightCandidates := append([]Candidate(nil), right.Candidates...)
	sortCandidates(leftCandidates)
	sortCandidates(rightCandidates)

	for i := range leftCandidates {
		if leftCandidates[i] != rightCandidates[i] {
			return false
		}
	}
	return true
}

func sortCandidates(candidates []Candidate) {
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].Score != candidates[j].Score {
			return candidates[i].Score > candidates[j].Score
		}
		return candidates[i].DocID < candidates[j].DocID
	})
}

func trafficFactor(sent, total int) float64 {
	if total == 0 {
		return 0
	}
	return float64(sent) / float64(total)
}

func withinTrafficLimit(sent, total int) bool {
	if sent == 0 {
		return true
	}
	if total == 0 {
		return false
	}
	return sent*10 <= total*13
}
