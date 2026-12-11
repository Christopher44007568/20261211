CXX ?= g++
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic -Iinclude

BUILD := build
CLI := $(BUILD)/brier-cli
TEST := $(BUILD)/test_brier

.PHONY: all test acceptance clean

all: $(CLI) $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(CLI): src/brier_cli.cpp include/brier_decomposition/brier.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/brier_cli.cpp -o $@

$(TEST): tests/test_brier.cpp include/brier_decomposition/brier.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_brier.cpp -o $@

test: $(TEST)
	./$(TEST)

acceptance:
	python3 acceptance.py

check: acceptance

clean:
	rm -rf $(BUILD)
