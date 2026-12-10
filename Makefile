CXX ?= g++
CXXFLAGS ?= -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic
TARGET := build/test_psi

.PHONY: all test clean

all: $(TARGET)

$(TARGET): tests/test_psi.cpp include/psi/population_stability_index.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude tests/test_psi.cpp -o $(TARGET)

test: $(TARGET)
	./$(TARGET)

clean:
	rm -rf build
