package promql

import (
	"fmt"
	"testing"
)

var benchmarkQueries = []string{
	"up",
	`http_requests_total{job="api", code=~"2.."}`,
	"rate(http_requests_total{job=\"api\"}[5m])",
	"sum by (job) (rate(http_requests_total[5m]))",
	"topk(3, quantile(0.9, rate(http_requests_total{code!=\"200\"}[10m])))",
	`label_replace(up{job="api"}, "instance", "$1", "instance", "([^:]+).*")`,
	"up offset 1h @ 1700000000",
	"rate(up[5m:1m]) + on(job) group_left(role) kube_pod_info",
}

var benchmarkSink Node

func BenchmarkParseSimple(b *testing.B) {
	query := "up"
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err := Parse(query)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkSink = result.AST
	}
}

func BenchmarkParseComplex(b *testing.B) {
	query := benchmarkQueries[4]
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err := Parse(query)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkSink = result.AST
	}
}

func BenchmarkParseCorpus(b *testing.B) {
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		query := benchmarkQueries[i%len(benchmarkQueries)]
		result, err := Parse(query)
		if err != nil {
			b.Fatalf("query %q: %v", query, err)
		}
		benchmarkSink = result.AST
	}
}

func ExampleParse() {
	result, err := Parse(`sum by (job) (rate(http_requests_total[5m]))`)
	if err != nil {
		panic(err)
	}
	fmt.Println(result.AST.NodeType())
	// Output: aggregate
}
