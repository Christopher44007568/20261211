#include "bittranspose/bittranspose.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace bittranspose;

namespace {

// The exact "bit-by-bit nested path" baseline: one branch per output bit.
void naiveTranspose(const std::uint64_t* src, std::uint64_t* dst,
                    std::size_t height, std::size_t width) {
    std::size_t srcStride = wordsForBits(width);
    std::size_t dstStride = wordsForBits(height);
    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            bool bit = ((src[r * srcStride + c / 64] >> (c % 64)) & 1ULL) != 0;
            std::uint64_t mask = 1ULL << (r % 64);
            std::uint64_t* out = dst + c * dstStride + r / 64;
            if (bit) *out |= mask;
            else *out &= ~mask;
        }
    }
}

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now() - start)
        .count();
}

template <typename Fn>
double benchMedian(Fn fn, int iterations) {
    std::vector<double> samples;
    samples.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        auto start = std::chrono::steady_clock::now();
        fn();
        samples.push_back(secondsSince(start));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main() {
    struct Shape {
        std::size_t height, width;
        int iterations;
    };
    const Shape shapes[] = {
        {1024, 1024, 30},
        {2048, 1024, 12},
        {512, 2048, 20},
    };

    std::mt19937_64 rng(0xC0FFEE123456789ULL);
    double worstSpeedup = 1e9;

    for (const auto& shape : shapes) {
        std::size_t h = shape.height, w = shape.width;
        std::vector<std::uint64_t> src(wordsForBits(w) * h);
        std::vector<std::uint64_t> fastDst(wordsForBits(h) * w, 0);
        std::vector<std::uint64_t> naiveDst(wordsForBits(h) * w, 0);
        for (auto& v : src) v = rng();

        double naiveTime = benchMedian(
            [&] { naiveTranspose(src.data(), naiveDst.data(), h, w); },
            std::max(3, shape.iterations / 3));
        double fastTime = benchMedian(
            [&] { transpose(src.data(), fastDst.data(), h, w); },
            shape.iterations);

        bool same = (fastDst == naiveDst);
        double speedup = naiveTime / fastTime;
        worstSpeedup = std::min(worstSpeedup, speedup);

        std::printf("%4zux%-4zu  naive %.4fs  fast %.6fs  speedup %5.2fx  %s\n",
                    h, w, naiveTime, fastTime, speedup,
                    same ? "match" : "MISMATCH");
        if (!same) return 2;
    }

    std::printf("worst speedup %.2fx (target >= 8x): %s\n", worstSpeedup,
                worstSpeedup >= 8.0 ? "PASS" : "FAIL");
    return worstSpeedup >= 8.0 ? 0 : 1;
}
