CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Iinclude

BUILD_DIR := build
ARTIFACT_DIR := artifacts
BIN := $(BUILD_DIR)/sliding-median
TEST_BIN := $(BUILD_DIR)/test_sliding_median
CORE_HEADER := include/sliding_median/sliding_median.hpp

.PHONY: all test bench acceptance clean

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR) $(ARTIFACT_DIR)

$(BIN): src/cli.cpp $(CORE_HEADER) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/cli.cpp -o $@

$(TEST_BIN): tests/test_sliding_median.cpp $(CORE_HEADER) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_sliding_median.cpp -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BIN)
	mkdir -p $(ARTIFACT_DIR)
	./$(BIN) bench --n 120000 --window 512 --rounds 3 --seed 20261211 \
		--output $(ARTIFACT_DIR)/benchmark-report.json

acceptance: all
	python3 acceptance.py

clean:
	rm -rf $(BUILD_DIR)
