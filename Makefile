CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wshadow -Wpedantic

BUILD_DIR := build
LIB := $(BUILD_DIR)/libhuber.so
BENCH := $(BUILD_DIR)/huber_bench

.PHONY: all build test acceptance bench clean

all: build

$(LIB): include/huber.h src/huber_core.cpp
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fPIC -shared -Iinclude src/huber_core.cpp -o $@

$(BENCH): bench/bench_huber.cpp src/huber_core.cpp include/huber.h
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Iinclude bench/bench_huber.cpp src/huber_core.cpp -o $@

build: $(LIB)

test: $(LIB)
	python3 -m unittest discover -s tests -v

acceptance: $(LIB)
	python3 acceptance.py

bench: $(BENCH)
	$(BENCH) --records 2000000 --shards 8 --repeats 7

clean:
	rm -rf $(BUILD_DIR)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
