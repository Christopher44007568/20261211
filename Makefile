CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -Wpedantic -Wshadow -Wconversion
CPPFLAGS ?= -Iinclude

BUILD_DIR := build
LIB_SRC := src/smiles.cpp
CLI_SRC := src/smiles_cli.cpp
TEST_SRC := tests/test_smiles.cpp

CLI_BIN := $(BUILD_DIR)/smiles_cli
TEST_BIN := $(BUILD_DIR)/smiles_tests
ASAN_BIN := $(BUILD_DIR)/smiles_tests_asan

.PHONY: all test asan clean run-acceptance bench

all: $(CLI_BIN) $(TEST_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(CLI_BIN): $(CLI_SRC) $(LIB_SRC) include/smiles/smiles.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(CLI_SRC) $(LIB_SRC) -o $@

$(TEST_BIN): $(TEST_SRC) $(LIB_SRC) include/smiles/smiles.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(TEST_SRC) $(LIB_SRC) -o $@

$(ASAN_BIN): $(TEST_SRC) $(LIB_SRC) include/smiles/smiles.hpp | $(BUILD_DIR)
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -Wpedantic -fsanitize=address,undefined \
		-fno-omit-frame-pointer $(CPPFLAGS) $(TEST_SRC) $(LIB_SRC) -o $@

test: $(TEST_BIN)
	$(TEST_BIN)

asan: $(ASAN_BIN)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(ASAN_BIN)

run-acceptance: $(CLI_BIN)
	python3 tests/acceptance.py

bench: $(CLI_BIN)
	$(CLI_BIN) bench --bytes 120000000 --rounds 7 --chunk-size 65536 \
		--gate-mbps 100 --state-limit 65536 --output artifacts/benchmark-report.json

clean:
	rm -rf $(BUILD_DIR)
