CXX ?= g++

BUILD_DIR := build
INCLUDE_DIR := include
SRC_DIR := src
TEST_DIR := tests
BENCH_DIR := bench
REPORT_DIR := reports

CXX_STANDARD := -std=c++17
WARN_FLAGS := -Wall -Wextra -Wpedantic -Wconversion -Wshadow
OPT_FLAGS ?= -O3 -march=native
COMMON_FLAGS := $(CXX_STANDARD) $(WARN_FLAGS) $(OPT_FLAGS) -I$(INCLUDE_DIR)
SHARED_FLAGS := -fPIC -fvisibility=hidden

CORE_SRCS := $(SRC_DIR)/scalar_batch.cpp $(SRC_DIR)/scalar_batch_c.cpp
LIB := $(BUILD_DIR)/libscalar_batch.so
TEST_BIN := $(BUILD_DIR)/test_scalar_batch
BENCH_BIN := $(BUILD_DIR)/bench_scalar

.PHONY: all lib test bench sanitize run-test run-bench acceptance benchmark memory clean

all: lib test bench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR) $(REPORT_DIR)

$(LIB): $(CORE_SRCS) $(INCLUDE_DIR)/scalar_batch.h $(INCLUDE_DIR)/scalar_batch_c.h | $(BUILD_DIR)
	$(CXX) $(COMMON_FLAGS) $(SHARED_FLAGS) -shared $(CORE_SRCS) -o $@

$(TEST_BIN): $(TEST_DIR)/test_scalar_batch.cpp $(CORE_SRCS) $(INCLUDE_DIR)/scalar_batch.h $(INCLUDE_DIR)/scalar_batch_c.h | $(BUILD_DIR)
	$(CXX) $(COMMON_FLAGS) $(TEST_DIR)/test_scalar_batch.cpp $(SRC_DIR)/scalar_batch.cpp $(SRC_DIR)/scalar_batch_c.cpp -o $@

$(BENCH_BIN): $(BENCH_DIR)/bench_scalar.cpp $(SRC_DIR)/scalar_batch.cpp $(INCLUDE_DIR)/scalar_batch.h | $(BUILD_DIR)
	$(CXX) $(COMMON_FLAGS) $(BENCH_DIR)/bench_scalar.cpp $(SRC_DIR)/scalar_batch.cpp -o $@

lib: $(LIB)

test: $(TEST_BIN)
	./$(TEST_BIN)

sanitize:
	$(CXX) $(CXX_STANDARD) -g -O1 -fsanitize=address,undefined \
		-fno-omit-frame-pointer $(WARN_FLAGS) -I$(INCLUDE_DIR) \
		$(TEST_DIR)/test_scalar_batch.cpp $(SRC_DIR)/scalar_batch.cpp \
		$(SRC_DIR)/scalar_batch_c.cpp -o $(BUILD_DIR)/test_scalar_asan
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
		./$(BUILD_DIR)/test_scalar_asan

bench: $(BENCH_BIN)
	./$(BENCH_BIN) --points 2000000 --degree 16 --iterations 7 --output $(REPORT_DIR)/native-benchmark-report.json

run-test: test

run-bench: bench

acceptance: lib
	python3 scripts/acceptance.py

benchmark: lib
	python3 benchmarks/benchmark_batch.py --points 300000 --degree 16 --repeats 7 --output $(REPORT_DIR)/benchmark-report.json

memory: lib
	python3 benchmarks/memory_gate.py --points 8000000 --degree 32 --output $(REPORT_DIR)/memory-report.json

clean:
	rm -rf $(BUILD_DIR)
