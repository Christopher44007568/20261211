CC ?= gcc
CFLAGS ?= -std=c11 -D_GNU_SOURCE -O2 -Wall -Wextra -Wshadow -Wpedantic \
           -Iinclude -Isrc

LIB_SRCS = \
    src/qpack.c \
    src/qpack_tables_data.c \
    src/huffman.c \
    src/wire.c \
    src/dynamic.c \
    src/encoder_stream.c \
    src/decoder.c \
    src/session.c

LIB_OBJS = $(patsubst src/%.c,build/%.o,$(LIB_SRCS))

PYTHON ?= python3

.PHONY: all test python-test bench clean asan-test

all: build/libqpack.so build/qpack-tests build/qpack-bench

build:
	mkdir -p build artifacts

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

build/libqpack.so: $(LIB_OBJS)
	$(CC) -shared -o $@ $(LIB_OBJS) -Wl,-soname,libqpack.so

build/qpack-tests: tests/test_qpack.c $(LIB_OBJS)
	$(CC) $(CFLAGS) $< $(LIB_OBJS) -o $@

build/qpack-bench: src/bench.c $(LIB_OBJS)
	$(CC) $(CFLAGS) $< $(LIB_OBJS) -o $@

test: all
	./build/qpack-tests
	PYTHONPATH=python $(PYTHON) -m unittest discover -s tests -p 'test_qpack_contract.py' -v

python-test: build/libqpack.so
	PYTHONPATH=python $(PYTHON) -m unittest discover -s tests -p 'test_qpack_contract.py' -v

bench: build/qpack-bench
	./build/qpack-bench --bytes 268435456 --warmup 20000 --json --gates \
		| tee artifacts/benchmark-report.json

asan-test:
	mkdir -p build/asan
	$(CC) -std=c11 -D_GNU_SOURCE -O1 -g -fsanitize=address,undefined \
	    -fno-omit-frame-pointer -Wall -Wextra -Wshadow -Wpedantic \
	    -Iinclude -Isrc -fPIC -c $(LIB_SRCS)
	for obj in *.o; do mv -f $$obj build/asan/; done
	$(CC) -std=c11 -D_GNU_SOURCE -O1 -g -fsanitize=address,undefined \
	    -fno-omit-frame-pointer -Iinclude -Isrc \
	    tests/test_qpack.c build/asan/*.o -o build/qpack-tests-asan
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
	    ./build/qpack-tests-asan

clean:
	rm -rf build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
