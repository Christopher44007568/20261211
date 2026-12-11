#include "bittranspose/bittranspose.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace bittranspose;

int main() {
    // height/width/stride swap contract: a h x w matrix produces a w x h
    // matrix whose stride is wordsForBits(h).
    std::size_t h = 100, w = 77;
    std::size_t srcStride = wordsForBits(w);
    std::size_t dstStride = wordsForBits(h);

    std::vector<std::uint64_t> src(srcStride * h, 0);
    std::vector<std::uint64_t> dst(dstStride * w, 0);

    // Set a diagonal pattern and check symmetric coordinates directly.
    for (std::size_t r = 0; r < std::min(h, w); ++r) {
        src[r * srcStride + r / 64] |= 1ULL << (r % 64);
    }

    transpose(src.data(), dst.data(), h, w, srcStride, dstStride);

    for (std::size_t r = 0; r < std::min(h, w); ++r) {
        std::uint64_t word = dst[r * dstStride + r / 64];
        assert((word & (1ULL << (r % 64))) != 0);
    }

    // Compact overload derives the swapped strides itself.
    std::vector<std::uint64_t> compactDst(wordsForBits(h) * w, 0);
    transpose(src.data(), compactDst.data(), h, w);
    assert(compactDst == dst);

    // wordsForBits boundary behavior.
    assert(wordsForBits(0) == 0);
    assert(wordsForBits(1) == 1);
    assert(wordsForBits(64) == 1);
    assert(wordsForBits(65) == 2);

    std::puts("api ok");
    return 0;
}
