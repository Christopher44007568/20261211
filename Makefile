.PHONY: fmt vet test race build demo bench acceptance clean

BENCH_EVENTS ?= 2000000
BENCH_WORKERS ?= 16

fmt:
	gofmt -w cmd snapshot

vet:
	go vet ./...

test:
	go test -count=1 ./...

race:
	go test -race -count=1 ./...

build:
	mkdir -p bin
	go build -o bin/evalplatform ./cmd/evalplatform

demo: build
	mkdir -p artifacts
	./bin/evalplatform demo --output artifacts/demo-report.json

bench: build
	mkdir -p artifacts
	./bin/evalplatform benchmark \
		--events $(BENCH_EVENTS) \
		--workers $(BENCH_WORKERS) \
		--chunk-size 10000 \
		--samples 10000 \
		--output artifacts/benchmark-report.json

acceptance: fmt vet race test demo bench
	bash scripts/check_reports.sh

clean:
	rm -rf bin
