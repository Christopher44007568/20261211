CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Iinclude
LDFLAGS ?=

BUILD := build
CORE_OBJ := $(BUILD)/robust_regression.o
CLI_OBJ := $(BUILD)/cli.o
TEST_OBJ := $(BUILD)/test_robust.o
BENCH_OBJ := $(BUILD)/bench_robust.o

CLI := $(BUILD)/rr_cli
TEST := $(BUILD)/test_robust
BENCH := $(BUILD)/bench_robust
LIB := $(BUILD)/librobust_regression.a

.PHONY: all clean test bench lib run-checks

all: $(LIB) $(CLI) $(TEST) $(BENCH)

lib: $(LIB)

$(LIB): $(CORE_OBJ)
	ar rcs $@ $^

$(BUILD):
	mkdir -p $(BUILD)

$(CORE_OBJ): src/robust_regression.cpp include/robust_regression.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CLI_OBJ): src/cli.cpp include/robust_regression.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_OBJ): tests/test_robust.cpp include/robust_regression.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -g -O1 -c $< -o $@

$(BENCH_OBJ): bench/bench_robust.cpp include/robust_regression.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CLI): $(CLI_OBJ) $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(TEST): $(TEST_OBJ) $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) -g -O1 $^ -o $@ $(LDFLAGS)

$(BENCH): $(BENCH_OBJ) $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

test: $(TEST)
	$(TEST)

bench: $(BENCH)
	$(BENCH) --json artifacts/benchmark-report.json

run-checks: all
	bash scripts/run_all.sh

clean:
	rm -rf $(BUILD)
