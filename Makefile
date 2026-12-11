CC ?= cc
AR ?= ar
CFLAGS ?= -O2 -Wall -Wextra -Wpedantic
CFLAGS += -std=c11 -D_GNU_SOURCE -Iinclude
LDFLAGS ?=
LDLIBS ?=

BUILD := build
LIB_A := $(BUILD)/libsmtpstream.a
LIB_SO := $(BUILD)/libsmtpstream.so
TEST_BIN := $(BUILD)/test_smtp
ASAN_BIN := $(BUILD)/test_smtp_asan
ASAN_SO := $(BUILD)/libsmtpstream_asan.so
CLI_BIN := $(BUILD)/smtp-stream
BENCH_BIN := $(BUILD)/smtp_bench

.PHONY: all lib test asan asan-lib cli bench clean

all: $(LIB_A) $(LIB_SO) $(TEST_BIN) $(CLI_BIN) $(BENCH_BIN)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/smtp.o: src/smtp.c include/smtpstream/smtp.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB_A): $(BUILD)/smtp.o
	$(AR) rcs $@ $^

$(LIB_SO): src/smtp.c include/smtpstream/smtp.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared $< -o $@

$(TEST_BIN): tests/test_smtp.c $(LIB_A) | $(BUILD)
	$(CC) $(CFLAGS) $< $(LIB_A) $(LDFLAGS) -o $@

$(CLI_BIN): src/cli.c $(LIB_A) | $(BUILD)
	$(CC) $(CFLAGS) src/cli.c $(LIB_A) $(LDFLAGS) -o $@

$(BENCH_BIN): bench/smtp_bench.c $(LIB_A) | $(BUILD)
	$(CC) $(CFLAGS) bench/smtp_bench.c $(LIB_A) $(LDLIBS) -o $@

test: $(TEST_BIN)
	$(TEST_BIN)

ASAN_FLAGS := -O1 -g -Wall -Wextra -Wpedantic -std=c11 -D_GNU_SOURCE \
	-Iinclude -fsanitize=address,undefined -fno-omit-frame-pointer

$(ASAN_BIN): tests/test_smtp.c src/smtp.c include/smtpstream/smtp.h | $(BUILD)
	$(CC) $(ASAN_FLAGS) $< src/smtp.c $(LDFLAGS) -o $@

ASAN_RUNTIME_DIR := $(dir $(realpath $(shell $(CC) -print-file-name=libasan.so.8)))

asan: $(ASAN_BIN)
	LD_LIBRARY_PATH="$(ASAN_RUNTIME_DIR):$$LD_LIBRARY_PATH" $(ASAN_BIN)

$(ASAN_SO): src/smtp.c | $(BUILD)
	$(CC) $(ASAN_FLAGS) -fPIC -shared $< -o $@

asan-lib: $(ASAN_SO)

bench: $(BENCH_BIN)
	$(BENCH_BIN) --bytes 268435456 --runs 5 \
		--report artifacts/benchmark-report.json

clean:
	rm -rf $(BUILD)
