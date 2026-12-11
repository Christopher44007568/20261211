CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
BUILD_DIR := build
LIBRARY := $(BUILD_DIR)/libcomplex_fft_batch.so

.PHONY: all lib test clean

all: lib

lib: $(LIBRARY)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIBRARY): cpp/fft_batch.cpp cpp/fft_batch.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fPIC -shared cpp/fft_batch.cpp -o $@

test: lib
	python3 -m unittest discover -s tests -v

acceptance: lib
	python3 acceptance.py

clean:
	rm -rf $(BUILD_DIR)
