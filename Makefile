.PHONY: all native test acceptance bench clean

CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic

all: native

native: build/libranking_native.so build/ranking_native_bench

build/libranking_native.so: native/ranking_core.cpp native/ranking_core.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fPIC -shared native/ranking_core.cpp -o $@

build/ranking_native_bench: native/bench_native.cpp native/ranking_core.cpp native/ranking_core.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) native/bench_native.cpp native/ranking_core.cpp -o $@

test: native
	python3 -m unittest discover -s tests -v

acceptance: native
	python3 acceptance.py

bench: native
	./build/ranking_native_bench --candidates 1000000 --users 20000 --rounds 7 --output artifacts/native-benchmark.json

clean:
	rm -rf build
