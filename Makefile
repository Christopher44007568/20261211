CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wshadow -Wpedantic -Iinclude
LDFLAGS ?=

BUILD_DIR := build
LIB := $(BUILD_DIR)/libbencode.a
CLI := $(BUILD_DIR)/bencode
BENCH := $(BUILD_DIR)/bencode-bench
TEST := $(BUILD_DIR)/test_bencode

CORE_SRC := src/bencode.cpp
CORE_OBJ := $(BUILD_DIR)/bencode.o

.PHONY: all clean test bench run-tests

all: $(LIB) $(CLI) $(BENCH) $(TEST)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(CORE_OBJ): $(CORE_SRC) include/bencode/bencode.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(CORE_OBJ)
	ar rcs $@ $^

$(CLI): src/cli.cpp $(LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB) $(LDFLAGS) -o $@

$(BENCH): src/bench.cpp $(LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB) $(LDFLAGS) -o $@

$(TEST): tests/test_bencode.cpp $(LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_CXXFLAGS) $< $(LIB) $(LDFLAGS) -o $@

test: $(TEST)
	$(TEST)

bench: $(BENCH)
	$(BENCH) --rounds=5 --gate-mbps=250 --output=artifacts/benchmark-report.json

clean:
	rm -rf $(BUILD_DIR)
