CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter -fPIC -ffp-contract=off

LIB := ../sparse_embedding_bag/native/libseb.so

.PHONY: all clean

all: $(LIB)

$(LIB): seb_kernel.cpp
	mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

clean:
	rm -f $(LIB)
