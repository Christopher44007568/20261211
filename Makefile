CXX ?= g++
CXX_STANDARD ?= -std=c++17
WARN_FLAGS ?= -Wall -Wextra -Wpedantic
INCLUDE_FLAGS := -Iinclude
THREAD_FLAGS := -pthread

BUILD_DIR := build
ARTIFACT_DIR := artifacts
TEST_BIN := $(BUILD_DIR)/test_rope
BENCH_BIN := $(BUILD_DIR)/bench_rope
HEADER := include/text_rope/rope.hpp

.PHONY: all test bench clean

all: $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR) $(ARTIFACT_DIR)

$(TEST_BIN): tests/test_rope.cpp $(HEADER) | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) -O2 $(WARN_FLAGS) $(INCLUDE_FLAGS) \
		$(THREAD_FLAGS) $< -o $@

$(BENCH_BIN): benchmarks/bench_rope.cpp $(HEADER) | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) -O3 $(WARN_FLAGS) $(INCLUDE_FLAGS) \
		$(THREAD_FLAGS) $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN) --json-out $(ARTIFACT_DIR)/benchmark-default.json

clean:
	rm -rf $(BUILD_DIR)
