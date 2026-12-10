CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c11

elfnote-dump: main.o elfnote.o
	$(CC) $(CFLAGS) -o $@ main.o elfnote.o

main.o: main.c elfnote.h
elfnote.o: elfnote.c elfnote.h

test: elfnote-dump
	python3 tests/run_tests.py

bench: elfnote-dump
	python3 tests/bench.py

clean:
	rm -f elfnote-dump main.o elfnote.o

.PHONY: test bench clean
