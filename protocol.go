package rankingaggregator

// TrafficLimitFactor is the maximum number of candidate records that may be
// transmitted for one aggregation, expressed as a fraction of raw candidates.
const TrafficLimitFactor = 1.3

// Candidate is one ranked document owned by a shard.
type Candidate struct {
	DocID string `json:"doc_id"`
	Score int64  `json:"score"`
}

// ShardResult is the response envelope sent by a shard.
type ShardResult struct {
	ShardID         string      `json:"shard_id"`
	Generation      int64       `json:"generation"`
	Candidates      []Candidate `json:"candidates"`
	TotalCandidates int         `json:"total_candidates"`
}

// AggregateRequest contains the requested generation, expected shards, and all
// responses that reached the coordinator.
type AggregateRequest struct {
	Generation     int64         `json:"generation"`
	K              int           `json:"k"`
	ExpectedShards []string      `json:"expected_shards"`
	Responses      []ShardResult `json:"responses"`
}

// RankedCandidate is a deduplicated document in the global ranking.
type RankedCandidate struct {
	DocID         string   `json:"doc_id"`
	Score         int64    `json:"score"`
	PrimarySource string   `json:"primary_source"`
	Sources       []string `json:"sources"`
}

// TrafficStats accounts for candidate-record traffic. Fixed JSON envelopes and
// request headers are not counted as candidate records.
type TrafficStats struct {
	SentCandidateRecords int     `json:"sent_candidate_records"`
	RawCandidateTotal    int     `json:"raw_candidate_total"`
	UniqueCandidateTotal int     `json:"unique_candidate_total"`
	Factor               float64 `json:"factor"`
	WithinLimit          bool    `json:"within_limit"`
}

// AggregateResult is the deterministic coordinator output.
type AggregateResult struct {
	Generation          int64             `json:"generation"`
	Top                 []RankedCandidate `json:"top"`
	Partial             bool              `json:"partial"`
	ReceivedShards      []string          `json:"received_shards"`
	MissingShards       []string          `json:"missing_shards"`
	StaleShards         []string          `json:"stale_shards"`
	FutureShards        []string          `json:"future_shards"`
	DuplicateCandidates int               `json:"duplicate_candidates"`
	Traffic             TrafficStats      `json:"traffic"`
}
