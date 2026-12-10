package rankingaggregator

import (
	"errors"
	"sync"
)

// LocalShard is an in-memory shard used by the HTTP adapter and deterministic
// simulation. Production shards can implement the same ShardResult contract.
type LocalShard struct {
	mu         sync.RWMutex
	id         string
	generation int64
	rawCount   int
	docs       []Candidate
}

func NewLocalShard(id string, generation int64, candidates []Candidate) (*LocalShard, error) {
	if id == "" {
		return nil, errors.New("shard id must not be empty")
	}
	if generation < 0 {
		return nil, errors.New("generation must not be negative")
	}
	shard := &LocalShard{id: id, generation: generation}
	if err := shard.Replace(generation, candidates); err != nil {
		return nil, err
	}
	return shard, nil
}

func (s *LocalShard) Replace(generation int64, candidates []Candidate) error {
	deduplicated := make(map[string]Candidate, len(candidates))
	for _, candidate := range candidates {
		if candidate.DocID == "" {
			return errors.New("candidate document id must not be empty")
		}
		existing, exists := deduplicated[candidate.DocID]
		if !exists || candidate.Score > existing.Score {
			deduplicated[candidate.DocID] = candidate
		}
	}

	docs := make([]Candidate, 0, len(deduplicated))
	for _, candidate := range deduplicated {
		docs = append(docs, candidate)
	}
	sortCandidates(docs)

	s.mu.Lock()
	defer s.mu.Unlock()
	if generation < s.generation {
		return errors.New("cannot replace a shard with an older generation")
	}
	s.generation = generation
	s.rawCount = len(candidates)
	s.docs = docs
	return nil
}

// TopCandidates returns the local top K and every document tied with the local
// Kth score. This tie extension prevents global tie-ID ordering from dropping
// a document that belongs in the global top K.
func (s *LocalShard) TopCandidates(k int) ShardResult {
	if k <= 0 {
		return ShardResult{ShardID: s.id}
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	end := k
	if end > len(s.docs) {
		end = len(s.docs)
	}
	if k < len(s.docs) {
		cutoff := s.docs[k-1].Score
		for end < len(s.docs) && s.docs[end].Score == cutoff {
			end++
		}
	}

	candidates := append([]Candidate(nil), s.docs[:end]...)
	return ShardResult{
		ShardID:         s.id,
		Generation:      s.generation,
		Candidates:      candidates,
		TotalCandidates: s.rawCount,
	}
}

func (s *LocalShard) ID() string {
	return s.id
}

func (s *LocalShard) Generation() int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.generation
}
