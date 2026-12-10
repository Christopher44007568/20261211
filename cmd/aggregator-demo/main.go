package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"

	rankingaggregator "rankingaggregator"
)

func main() {
	shards := []*rankingaggregator.LocalShard{
		mustShard("shard-a", 9, []rankingaggregator.Candidate{
			{DocID: "doc-1", Score: 100},
			{DocID: "doc-2", Score: 95},
			{DocID: "doc-3", Score: 95},
			{DocID: "doc-1", Score: 90},
		}),
		mustShard("shard-b", 9, []rankingaggregator.Candidate{
			{DocID: "doc-2", Score: 99},
			{DocID: "doc-4", Score: 95},
			{DocID: "doc-5", Score: 90},
		}),
		mustShard("shard-c", 9, []rankingaggregator.Candidate{
			{DocID: "doc-1", Score: 101},
			{DocID: "doc-6", Score: 96},
			{DocID: "doc-7", Score: 95},
		}),
	}

	servers := make([]*http.Server, 0, len(shards))
	endpoints := make([]rankingaggregator.ShardEndpoint, 0, len(shards))
	for index, shard := range shards {
		mux := http.NewServeMux()
		rankingaggregator.RegisterHTTPHandlers(mux, "/candidates", shard)
		server := &http.Server{
			Addr:    fmt.Sprintf("127.0.0.1:1808%d", index+1),
			Handler: mux,
		}
		go func() {
			if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
				log.Fatalf("shard server failed: %v", err)
			}
		}()
		servers = append(servers, server)
		endpoints = append(endpoints, rankingaggregator.ShardEndpoint{
			ShardID:  shard.ID(),
			Endpoint: "http://" + server.Addr + "/candidates",
		})
	}
	defer func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		for _, server := range servers {
			_ = server.Shutdown(shutdownCtx)
		}
	}()

	time.Sleep(20 * time.Millisecond)
	start := time.Now()
	result, err := rankingaggregator.FanOut(context.Background(), rankingaggregator.FanOutConfig{
		Generation: 9,
		K:          3,
		Endpoints:  endpoints,
		Timeout:    50 * time.Millisecond,
	})
	if err != nil {
		log.Fatalf("aggregation failed: %v", err)
	}

	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(result); err != nil {
		log.Fatalf("encode result failed: %v", err)
	}
	fmt.Fprintf(os.Stderr, "aggregation latency: %s\n", time.Since(start))
}

func mustShard(id string, generation int64, candidates []rankingaggregator.Candidate) *rankingaggregator.LocalShard {
	shard, err := rankingaggregator.NewLocalShard(id, generation, candidates)
	if err != nil {
		log.Fatalf("create shard %s failed: %v", id, err)
	}
	return shard
}
