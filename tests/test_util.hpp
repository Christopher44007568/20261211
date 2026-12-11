#ifndef BITTRANSPOSE_TESTS_TEST_UTIL_HPP
#define BITTRANSPOSE_TESTS_TEST_UTIL_HPP

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace bittranspose_test {

class Rng {
public:
    explicit Rng(std::uint64_t seed) : engine_(seed) {}

    std::uint64_t next() { return engine_(); }

private:
    std::mt19937_64 engine_;
};

inline std::vector<std::uint64_t> makeBuffer(std::size_t words,
                                             std::uint64_t fill) {
    return std::vector<std::uint64_t>(words, fill);
}

// Build a source matrix whose valid bits are random but whose padding bits are
// set to recognizable garbage so any accidental copy is detectable.
inline std::vector<std::uint64_t> makeSource(std::size_t height, std::size_t width,
                                             std::size_t strideWords,
                                             Rng& rng,
                                             std::uint64_t paddingFill) {
    std::vector<std::uint64_t> buf(strideWords * height, paddingFill);
    std::size_t validWords = (width + 63) / 64;
    std::size_t tailBits = width % 64;

    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t w = 0; w < validWords; ++w) {
            std::uint64_t value = rng.next();
            bool isTail = (w + 1 == validWords && tailBits != 0);
            if (isTail) {
                std::uint64_t keep = (~std::uint64_t(0)) >> (64 - tailBits);
                value = (value & keep) | (paddingFill & ~keep);
            }
            buf[r * strideWords + w] = value;
        }
    }
    return buf;
}

inline std::uint64_t paddingFillFor(int variant) {
    static const std::uint64_t fills[] = {
        0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL,
        0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL,
        0xDEADBEEFCAFEBABEULL};
    return fills[variant % 5];
}

} // namespace bittranspose_test

#endif // BITTRANSPOSE_TESTS_TEST_UTIL_HPP
