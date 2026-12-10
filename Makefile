CC ?= cc
CFLAGS ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic -D_GNU_SOURCE
LDLIBS ?=

BUILD_DIR := build
INCLUDE_FLAGS := -Iinclude -Isrc
CORE_OBJECTS := $(BUILD_DIR)/ubbp.o $(BUILD_DIR)/report.o $(BUILD_DIR)/workload.o

.PHONY: all test acceptance bench clean tables

all: $(BUILD_DIR)/ubbp $(BUILD_DIR)/ubbp-bench $(BUILD_DIR)/test_ubbp

tables: src/ubbp_generated_tables.h

src/ubbp_generated_tables.h: tools/generate_tables.py
	python3 tools/generate_tables.py

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c include/ubbp.h include/ubbp_report.h src/ubbp_generated_tables.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCLUDE_FLAGS) -c $< -o $@

$(BUILD_DIR)/ubbp: src/cli.c $(CORE_OBJECTS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCLUDE_FLAGS) src/cli.c $(CORE_OBJECTS) -o $@ $(LDLIBS)

$(BUILD_DIR)/ubbp-bench: src/bench.c $(CORE_OBJECTS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCLUDE_FLAGS) src/bench.c $(CORE_OBJECTS) -o $@ $(LDLIBS)

$(BUILD_DIR)/test_ubbp: tests/test_ubbp.c $(CORE_OBJECTS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCLUDE_FLAGS) tests/test_ubbp.c $(CORE_OBJECTS) -o $@ $(LDLIBS)

test: $(BUILD_DIR)/test_ubbp
	$(BUILD_DIR)/test_ubbp

acceptance: all
	python3 tests/acceptance.py

bench: $(BUILD_DIR)/ubbp-bench
	mkdir -p artifacts
	$(BUILD_DIR)/ubbp-bench --json artifacts/benchmark-report.json

clean:
	rm -rf $(BUILD_DIR)
