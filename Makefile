CC ?= cc
AR ?= ar
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow
CPPFLAGS ?= -Iinclude
LDFLAGS ?=

BUILD := build
LIB := $(BUILD)/libzfn.a
CLI := $(BUILD)/zfn
TEST := $(BUILD)/test_zfn
BENCH := $(BUILD)/bench_zfn
SAN_TEST := $(BUILD)/test_zfn_sanitize

CORE_SRC := src/zfn.c
CLI_SRC := src/zfn_cli.c
TEST_SRC := tests/test_zfn.c
BENCH_SRC := bench/zfn_bench.c

.PHONY: all clean test sanitize bench run-all

all: $(CLI) $(TEST) $(BENCH)

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): $(CORE_SRC) include/zfn/zfn.h src/zfn_xxh64.h | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $(CORE_SRC) -o $(BUILD)/zfn.o
	$(AR) rcs $@ $(BUILD)/zfn.o

$(CLI): $(CLI_SRC) $(CORE_SRC) include/zfn/zfn.h src/zfn_xxh64.h | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(CLI_SRC) $(CORE_SRC) $(LDFLAGS) -o $@

$(TEST): $(TEST_SRC) $(CORE_SRC) include/zfn/zfn.h src/zfn_xxh64.h | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(TEST_SRC) $(CORE_SRC) $(LDFLAGS) -o $@

$(BENCH): $(BENCH_SRC) $(CORE_SRC) include/zfn/zfn.h src/zfn_xxh64.h | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(BENCH_SRC) $(CORE_SRC) $(LDFLAGS) -o $@

$(SAN_TEST): $(TEST_SRC) $(CORE_SRC) include/zfn/zfn.h src/zfn_xxh64.h | $(BUILD)
	$(CC) -std=c11 -g -O1 -Wall -Wextra -Wpedantic -Wshadow \
		-fsanitize=address,undefined -fno-omit-frame-pointer \
		-static-libasan -static-libubsan \
		$(CPPFLAGS) $(TEST_SRC) $(CORE_SRC) -o $@

test: $(TEST)
	./$(TEST)

sanitize: $(SAN_TEST)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
	UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
	./$(SAN_TEST)

bench: $(BENCH)
	./$(BENCH) --bytes 134217728 --chunk-size 65536 --runs 3 \
		--report artifacts/benchmark-report.json

run-all:
	python3 run_all_tests.py

clean:
	rm -rf $(BUILD)
