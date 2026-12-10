package rankingaggregator

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
	"time"
)

func TestFanOutAggregatesHTTPShardResponses(t *testing.T) {
	shardA, err := NewLocalShard("a", 4, []Candidate{
		{DocID: "shared", Score: 10},
		{DocID: "only-a", Score: 9},
		{DocID: "tied-a", Score: 8},
	})
	if err != nil {
		t.Fatalf("NewLocalShard a returned error: %v", err)
	}
	shardB, err := NewLocalShard("b", 4, []Candidate{
		{DocID: "shared", Score: 11},
		{DocID: "only-b", Score: 9},
		{DocID: "tied-b", Score: 8},
	})
	if err != nil {
		t.Fatalf("NewLocalShard b returned error: %v", err)
	}

	muxA := http.NewServeMux()
	RegisterHTTPHandlers(muxA, "/candidates", shardA)
	muxB := http.NewServeMux()
	RegisterHTTPHandlers(muxB, "/candidates", shardB)
	serverA := httptest.NewServer(muxA)
	serverB := httptest.NewServer(muxB)
	defer serverA.Close()
	defer serverB.Close()

	got, err := FanOut(context.Background(), FanOutConfig{
		Generation: 4,
		K:          2,
		Endpoints: []ShardEndpoint{
			{ShardID: "a", Endpoint: serverA.URL + "/candidates"},
			{ShardID: "b", Endpoint: serverB.URL + "/candidates"},
		},
		Timeout: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("FanOut returned error: %v", err)
	}

	want := []RankedCandidate{
		{DocID: "shared", Score: 11, PrimarySource: "b", Sources: []string{"a", "b"}},
		{DocID: "only-a", Score: 9, PrimarySource: "a", Sources: []string{"a"}},
	}
	if !reflect.DeepEqual(got.Top, want) {
		t.Fatalf("unexpected HTTP aggregation\n got: %#v\nwant: %#v", got.Top, want)
	}
	if got.Partial {
		t.Fatalf("Partial = true with all shards present: %#v", got)
	}
}

func TestFanOutMarksSlowShardAsMissing(t *testing.T) {
	fastMux := http.NewServeMux()
	fastShard, err := NewLocalShard("fast", 2, []Candidate{{DocID: "fast-doc", Score: 1}})
	if err != nil {
		t.Fatalf("NewLocalShard returned error: %v", err)
	}
	RegisterHTTPHandlers(fastMux, "/candidates", fastShard)
	fastServer := httptest.NewServer(fastMux)
	defer fastServer.Close()

	slowServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(80 * time.Millisecond)
		writeJSON(w, http.StatusOK, ShardResult{
			ShardID:         "slow",
			Generation:      2,
			TotalCandidates: 1,
			Candidates:      []Candidate{{DocID: "slow-doc", Score: 100}},
		})
	}))
	defer slowServer.Close()

	got, err := FanOut(context.Background(), FanOutConfig{
		Generation: 2,
		K:          1,
		Endpoints: []ShardEndpoint{
			{ShardID: "fast", Endpoint: fastServer.URL + "/candidates"},
			{ShardID: "slow", Endpoint: slowServer.URL + "/candidates"},
		},
		Timeout: 25 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("FanOut returned error: %v", err)
	}
	if !reflect.DeepEqual(got.MissingShards, []string{"slow"}) {
		t.Fatalf("MissingShards = %#v, want [slow]", got.MissingShards)
	}
	if len(got.Top) != 1 || got.Top[0].DocID != "fast-doc" {
		t.Fatalf("slow shard affected partial ranking: %#v", got.Top)
	}
	if !got.Partial {
		t.Fatal("Partial = false, want true")
	}
}

func TestFanOutClassifiesVersionMismatch(t *testing.T) {
	currentMux := http.NewServeMux()
	currentShard, err := NewLocalShard("current", 5, []Candidate{{DocID: "current-doc", Score: 1}})
	if err != nil {
		t.Fatalf("NewLocalShard current returned error: %v", err)
	}
	RegisterHTTPHandlers(currentMux, "/candidates", currentShard)
	currentServer := httptest.NewServer(currentMux)
	defer currentServer.Close()

	oldMux := http.NewServeMux()
	oldShard, err := NewLocalShard("old", 4, []Candidate{{DocID: "old-doc", Score: 100}})
	if err != nil {
		t.Fatalf("NewLocalShard old returned error: %v", err)
	}
	RegisterHTTPHandlers(oldMux, "/candidates", oldShard)
	oldServer := httptest.NewServer(oldMux)
	defer oldServer.Close()

	got, err := FanOut(context.Background(), FanOutConfig{
		Generation: 5,
		K:          1,
		Endpoints: []ShardEndpoint{
			{ShardID: "current", Endpoint: currentServer.URL + "/candidates"},
			{ShardID: "old", Endpoint: oldServer.URL + "/candidates"},
		},
		Timeout: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("FanOut returned error: %v", err)
	}
	if !reflect.DeepEqual(got.StaleShards, []string{"old"}) {
		t.Fatalf("StaleShards = %#v, want [old]", got.StaleShards)
	}
	if len(got.Top) != 1 || got.Top[0].DocID != "current-doc" {
		t.Fatalf("stale shard entered ranking: %#v", got.Top)
	}
}

func TestFanOutClassifiesFutureShard(t *testing.T) {
	currentMux := http.NewServeMux()
	currentShard, err := NewLocalShard("current", 5, []Candidate{{DocID: "current-doc", Score: 1}})
	if err != nil {
		t.Fatalf("NewLocalShard current returned error: %v", err)
	}
	RegisterHTTPHandlers(currentMux, "/candidates", currentShard)
	currentServer := httptest.NewServer(currentMux)
	defer currentServer.Close()

	futureMux := http.NewServeMux()
	futureShard, err := NewLocalShard("future", 6, []Candidate{{DocID: "future-doc", Score: 100}})
	if err != nil {
		t.Fatalf("NewLocalShard future returned error: %v", err)
	}
	RegisterHTTPHandlers(futureMux, "/candidates", futureShard)
	futureServer := httptest.NewServer(futureMux)
	defer futureServer.Close()

	got, err := FanOut(context.Background(), FanOutConfig{
		Generation: 5,
		K:          1,
		Endpoints: []ShardEndpoint{
			{ShardID: "current", Endpoint: currentServer.URL + "/candidates"},
			{ShardID: "future", Endpoint: futureServer.URL + "/candidates"},
		},
		Timeout: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("FanOut returned error: %v", err)
	}
	if !reflect.DeepEqual(got.FutureShards, []string{"future"}) {
		t.Fatalf("FutureShards = %#v, want [future]", got.FutureShards)
	}
	if len(got.Top) != 1 || got.Top[0].DocID != "current-doc" {
		t.Fatalf("future shard entered ranking: %#v", got.Top)
	}
}

func TestFanOutRejectsDuplicateEndpoints(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, ShardResult{ShardID: "same", Generation: 1})
	}))
	defer server.Close()

	_, err := FanOut(context.Background(), FanOutConfig{
		Generation: 1,
		K:          1,
		Endpoints: []ShardEndpoint{
			{ShardID: "same", Endpoint: server.URL},
			{ShardID: "same", Endpoint: server.URL},
		},
	})
	if err == nil {
		t.Fatal("FanOut accepted duplicate shard endpoints")
	}
}

func TestFanOutRejectsClientTimeoutShorterThanFanoutTimeout(t *testing.T) {
	_, err := FanOut(context.Background(), FanOutConfig{
		Generation: 1,
		K:          1,
		Timeout:    50 * time.Millisecond,
		Client:     &http.Client{Timeout: time.Millisecond},
		Endpoints: []ShardEndpoint{
			{ShardID: "s1", Endpoint: "http://127.0.0.1:1/candidates"},
		},
	})
	if err == nil {
		t.Fatal("FanOut accepted a client timeout shorter than its fanout timeout")
	}
}

func TestFanOutRejectsNegativeGeneration(t *testing.T) {
	_, err := FanOut(context.Background(), FanOutConfig{
		Generation: -1,
		K:          1,
		Endpoints: []ShardEndpoint{
			{ShardID: "s1", Endpoint: "http://127.0.0.1:1/candidates"},
		},
	})
	if err == nil {
		t.Fatal("FanOut accepted a negative generation")
	}
}

func TestShardHandlerRejectsInvalidQuery(t *testing.T) {
	shard, err := NewLocalShard("s1", 1, []Candidate{{DocID: "doc", Score: 1}})
	if err != nil {
		t.Fatalf("NewLocalShard returned error: %v", err)
	}
	mux := http.NewServeMux()
	RegisterHTTPHandlers(mux, "/candidates", shard)
	server := httptest.NewServer(mux)
	defer server.Close()

	invalidRequests := []string{
		server.URL + "/candidates",
		server.URL + "/candidates?k=0",
		server.URL + "/candidates?k=1&generation=-1",
	}
	for _, requestURL := range invalidRequests {
		resp, err := http.Get(requestURL)
		if err != nil {
			t.Fatalf("GET %q returned error: %v", requestURL, err)
		}
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("GET %q status = %d, want %d", requestURL, resp.StatusCode, http.StatusBadRequest)
		}
		resp.Body.Close()
	}
}
