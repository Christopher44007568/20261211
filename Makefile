CC ?= gcc
CFLAGS ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic -Werror -D_POSIX_C_SOURCE=200809L
SANITIZE_CFLAGS ?= -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror \
	-D_POSIX_C_SOURCE=200809L -fsanitize=address,undefined \
	-fno-omit-frame-pointer -static-libasan -static-libubsan
CPPFLAGS ?= -Iinclude

BUILD_DIR := build
CLI := $(BUILD_DIR)/flacmeta
UNIT_TEST := $(BUILD_DIR)/flacmeta_tests
ASAN_TEST := $(BUILD_DIR)/flacmeta_tests_asan

PARSER_SRC := src/flac_parser.c
CLI_SRC := src/flac_cli.c
TEST_SRC := tests/test_flac_parser.c
HEADER := include/flacmeta/flacmeta.h

.PHONY: all build-asan test test-asan acceptance bench clean

all: $(CLI) $(UNIT_TEST)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(CLI): $(PARSER_SRC) $(CLI_SRC) $(HEADER) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(PARSER_SRC) $(CLI_SRC) -o $@

$(UNIT_TEST): $(PARSER_SRC) $(TEST_SRC) $(HEADER) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(PARSER_SRC) $(TEST_SRC) -o $@

$(ASAN_TEST): $(PARSER_SRC) $(TEST_SRC) $(HEADER) | $(BUILD_DIR)
	$(CC) $(SANITIZE_CFLAGS) $(CPPFLAGS) $(PARSER_SRC) $(TEST_SRC) -o $@

build-asan: $(ASAN_TEST)

test: $(UNIT_TEST)
	./$(UNIT_TEST)

test-asan: $(ASAN_TEST)
	./$(ASAN_TEST)

acceptance: $(CLI) $(UNIT_TEST)
	python3 tests/acceptance.py

bench: $(CLI)
	./$(CLI) bench --bytes 67108864 --chunk-size 65536 --rounds 5 --warmup 1 \
		--gate-mbps 300 --report artifacts/benchmark-report.json

clean:
	rm -rf $(BUILD_DIR)
