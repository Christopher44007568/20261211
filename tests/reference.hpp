#ifndef BITTRANSPOSE_TESTS_REFERENCE_HPP
#define BITTRANSPOSE_TESTS_REFERENCE_HPP

#include <cstddef>
#include <cstdint>

namespace bittranspose_test {

// Bit-by-bit reference transpose. Mirrors the production contract: only valid
// destination bits are touched, so pre-existing destination padding survives.
inline void referenceTranspose(const std::uint64_t* src, std::uint64_t* dst,
                               std::size_t height, std::size_t width,
                               std::size_t srcStrideWords,
                               std::size_t dstStrideWords) noexcept {
    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            std::uint64_t srcWord = src[r * srcStrideWords + c / 64];
            bool bit = ((srcWord >> (c % 64)) & 1ULL) != 0;

            // Destination matrix is width x height: source (r, c) -> (c, r).
            std::uint64_t* dstWord = dst + c * dstStrideWords + r / 64;
            std::uint64_t mask = 1ULL << (r % 64);
            if (bit) {
                *dstWord |= mask;
            } else {
                *dstWord &= ~mask;
            }
        }
    }
}

} // namespace bittranspose_test

#endif // BITTRANSPOSE_TESTS_REFERENCE_HPP
