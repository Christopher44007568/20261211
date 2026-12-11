CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -std=c99 -Iinclude

all: test_ber bench_ber

test_ber: tests/test_ber.c src/ber_parser.c include/ber_parser.h
	$(CC) $(CFLAGS) -o $@ tests/test_ber.c src/ber_parser.c

bench_ber: bench/bench.c src/ber_parser.c include/ber_parser.h
	$(CC) $(CFLAGS) -o $@ bench/bench.c src/ber_parser.c

test: test_ber
	./test_ber

bench: bench_ber
	./bench_ber

clean:
	rm -f test_ber bench_ber

.PHONY: all test bench clean
