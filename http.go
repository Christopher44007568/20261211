package rankingaggregator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

const defaultHTTPTimeout = 50 * time.Millisecond

// RegisterHTTPHandlers exposes a local shard's candidate service.
func RegisterHTTPHandlers(mux *http.ServeMux, path string, shard *LocalShard) {
	mux.HandleFunc(path, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		k, ok := parseK(r.URL)
		if !ok {
			http.Error(w, "k must be a positive integer", http.StatusBadRequest)
			return
		}

		if values := r.URL.Query(); values.Has("generation") {
			requestedGeneration, err := strconv.ParseInt(values.Get("generation"), 10, 64)
			if err != nil || requestedGeneration < 0 {
				http.Error(w, "generation must be a non-negative integer", http.StatusBadRequest)
				return
			}
		}
		writeJSON(w, http.StatusOK, shard.TopCandidates(k))
	})
}

// ShardEndpoint maps a shard id to its HTTP endpoint.
type ShardEndpoint struct {
	ShardID  string
	Endpoint string
}

// FanOutConfig controls one distributed aggregation request.
type FanOutConfig struct {
	Generation int64
	K          int
	Endpoints  []ShardEndpoint
	Client     *http.Client
	Timeout    time.Duration
}

// FanOut requests all shard endpoints concurrently, then applies the same
// deterministic aggregation used by the in-memory path.
func FanOut(ctx context.Context, cfg FanOutConfig) (*AggregateResult, error) {
	if len(cfg.Endpoints) == 0 {
		return nil, errors.New("endpoints must not be empty")
	}
	if cfg.K <= 0 {
		return nil, errors.New("k must be positive")
	}
	if cfg.Generation < 0 {
		return nil, errors.New("generation must not be negative")
	}
	seenEndpoints := make(map[string]struct{}, len(cfg.Endpoints))
	for _, endpoint := range cfg.Endpoints {
		if endpoint.ShardID == "" {
			return nil, errors.New("endpoint shard id must not be empty")
		}
		if endpoint.Endpoint == "" {
			return nil, errors.New("endpoint URL must not be empty")
		}
		if _, duplicated := seenEndpoints[endpoint.ShardID]; duplicated {
			return nil, fmt.Errorf("duplicate endpoint for shard %q", endpoint.ShardID)
		}
		seenEndpoints[endpoint.ShardID] = struct{}{}
	}

	timeout := cfg.Timeout
	if timeout == 0 {
		timeout = defaultHTTPTimeout
	}
	client := cfg.Client
	if client == nil {
		client = &http.Client{Timeout: timeout}
	}

	type responseOrError struct {
		response ShardResult
		err      error
	}

	requestCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	if client.Timeout > 0 && timeout > client.Timeout {
		return nil, fmt.Errorf("client timeout %s is shorter than fanout timeout %s", client.Timeout, timeout)
	}

	results := make(chan responseOrError, len(cfg.Endpoints))
	for _, endpoint := range cfg.Endpoints {
		go func(endpoint ShardEndpoint) {
			requestURL, err := buildEndpointURL(endpoint.Endpoint, cfg.K, cfg.Generation)
			if err != nil {
				results <- responseOrError{err: err}
				return
			}

			req, err := http.NewRequestWithContext(requestCtx, http.MethodGet, requestURL, nil)
			if err != nil {
				results <- responseOrError{err: err}
				return
			}

			resp, err := client.Do(req)
			if err != nil {
				results <- responseOrError{err: err}
				return
			}
			defer resp.Body.Close()

			if resp.StatusCode != http.StatusOK {
				body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
				results <- responseOrError{err: fmt.Errorf("shard %q returned HTTP %d: %s", endpoint.ShardID, resp.StatusCode, strings.TrimSpace(string(body)))}
				return
			}

			var result ShardResult
			if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
				results <- responseOrError{err: err}
				return
			}
			if result.ShardID == "" {
				result.ShardID = endpoint.ShardID
			}
			if result.ShardID != endpoint.ShardID {
				results <- responseOrError{err: fmt.Errorf("endpoint returned shard %q, expected %q", result.ShardID, endpoint.ShardID)}
				return
			}
			results <- responseOrError{response: result}
		}(endpoint)
	}

	responses := make([]ShardResult, 0, len(cfg.Endpoints))
	for i := 0; i < len(cfg.Endpoints); i++ {
		outcome := <-results
		if outcome.err != nil {
			continue
		}
		responses = append(responses, outcome.response)
	}

	expected := make([]string, 0, len(cfg.Endpoints))
	for _, endpoint := range cfg.Endpoints {
		expected = append(expected, endpoint.ShardID)
	}
	return Aggregate(AggregateRequest{
		Generation:     cfg.Generation,
		K:              cfg.K,
		ExpectedShards: expected,
		Responses:      responses,
	})
}

func parseK(requestURL *url.URL) (int, bool) {
	values := requestURL.Query()
	if !values.Has("k") {
		return 0, false
	}
	k, err := strconv.Atoi(values.Get("k"))
	if err != nil || k <= 0 {
		return 0, false
	}
	return k, true
}

func buildEndpointURL(endpoint string, k int, generation int64) (string, error) {
	parsed, err := url.Parse(endpoint)
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return "", fmt.Errorf("invalid endpoint %q", endpoint)
	}

	query := parsed.Query()
	query.Set("k", fmt.Sprint(k))
	query.Set("generation", fmt.Sprint(generation))
	parsed.RawQuery = query.Encode()
	return parsed.String(), nil
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
