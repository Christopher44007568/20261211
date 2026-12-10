CXX ?= g++
CXXSTD ?= -std=c++17
WARN_FLAGS ?= -Wall -Wextra -Wpedantic -Wno-array-bounds -Wno-stringop-overflow -Wno-stringop-overread
OPT_FLAGS ?= -O2
CXXFLAGS ?= $(OPT_FLAGS) $(CXXSTD) $(WARN_FLAGS) -Iinclude

BUILD := build
CLI := $(BUILD)/hull_batch
TEST_BIN := $(BUILD)/hull_tests
BENCH_BIN := $(BUILD)/hull_bench

HEADERS := include/hull_batch/hull_batch.hpp include/hull_batch/json_min.hpp

.PHONY: all test bench memory acceptance run-acceptance clean

all: $(CLI) $(TEST_BIN) $(BENCH_BIN)

$(BUILD):
	mkdir -p $(BUILD) artifacts

$(CLI): src/hull_cli.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(TEST_BIN): tests/hull_tests.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BENCH_BIN): bench/hull_bench.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	mkdir -p artifacts
	./$(BENCH_BIN) --scenario parabola --n 20000 --repeats 5 \
		--report artifacts/benchmark-report.json

memory: $(BENCH_BIN)
	mkdir -p artifacts
	./$(BENCH_BIN) --mode memory --api indexed --n 10000000 \
		--report artifacts/memory-report.json

acceptance: all
	python3 tests/acceptance.py

run-acceptance: acceptance

clean:
	rm -rf $(BUILD)
