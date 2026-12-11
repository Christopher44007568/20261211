CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude -Itests

BUILD_DIR := build

.PHONY: all test bench clean

all: test bench

test: $(BUILD_DIR)/bittranspose_test $(BUILD_DIR)/bittranspose_api_test
	$(BUILD_DIR)/bittranspose_test
	$(BUILD_DIR)/bittranspose_api_test

bench: $(BUILD_DIR)/bittranspose_bench
	$(BUILD_DIR)/bittranspose_bench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/bittranspose_test: tests/test_bittranspose.cpp tests/reference.hpp tests/test_util.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_bittranspose.cpp -o $@

$(BUILD_DIR)/bittranspose_api_test: tests/test_api.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_api.cpp -o $@

$(BUILD_DIR)/bittranspose_bench: bench/bench_bittranspose.cpp | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 -DNDEBUG -Iinclude bench/bench_bittranspose.cpp -o $@

clean:
	rm -rf $(BUILD_DIR)
