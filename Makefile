.PHONY: all build test bench clean

all: build

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

test: build
	ctest --test-dir build --output-on-failure

bench: build
	./build/bd4_benchmark 1048576 4

clean:
	rm -rf build
