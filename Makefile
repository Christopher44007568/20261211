CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS ?=

BUILD := build
LIB := $(BUILD)/libel_interval.so
CLI := $(BUILD)/el_cli
TEST := $(BUILD)/test_el
BENCH := $(BUILD)/el_bench

.PHONY: all test bench acceptance checks clean asan

all: $(LIB) $(CLI) $(TEST) $(BENCH)

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): src/el_abi.cpp include/el/empirical_likelihood.hpp include/el/c_api.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@ $(LDFLAGS)

$(CLI): src/el_cli.cpp include/el/empirical_likelihood.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(TEST): tests/test_el.cpp include/el/empirical_likelihood.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -g $< -o $@ $(LDFLAGS)

$(BENCH): bench/el_bench.cpp include/el/empirical_likelihood.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -g $< -o $@ $(LDFLAGS)

test: $(TEST)
	./$(TEST)

bench: $(BENCH)
	./$(BENCH) --samples 300 --n 2000 --warmup 20 --json artifacts/benchmark-report.json

acceptance: all
	python3 tests/acceptance.py

checks: test acceptance bench

asan:
	$(CXX) -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude tests/test_el.cpp -o $(BUILD)/test_el_asan
	./$(BUILD)/test_el_asan
	$(CXX) -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude src/el_cli.cpp -o $(BUILD)/el_cli_asan

clean:
	rm -rf $(BUILD)
