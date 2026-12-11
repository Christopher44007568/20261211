#include "bittranspose/bittranspose.hpp"
#include "reference.hpp"
#include "test_util.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace bittranspose;
using namespace bittranspose_test;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_failures;                                                                 \
            std::printf("CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
        }                                                                                 \
    } while (0)

struct CaseResult {
    bool equal;
    std::string detail;
};

CaseResult runSingle(std::size_t height, std::size_t width,
                     std::size_t srcStride, std::size_t dstStride,
                     std::uint64_t seed, std::uint64_t padFill) {
    Rng rng(seed);
    auto src = makeSource(height, width, srcStride, rng, padFill);

    std::size_t dstWords = dstStride * width;
    auto expected = makeBuffer(dstWords, padFill);
    auto actual = makeBuffer(dstWords, padFill);

    referenceTranspose(src.data(), expected.data(), height, width,
                       srcStride, dstStride);
    transpose(src.data(), actual.data(), height, width, srcStride, dstStride);

    for (std::size_t i = 0; i < dstWords; ++i) {
        if (actual[i] != expected[i]) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "word %zu actual %016llx expected %016llx "
                          "(h=%zu w=%zu sstride=%zu dstride=%zu)",
                          i, (unsigned long long)actual[i],
                          (unsigned long long)expected[i], height, width,
                          srcStride, dstStride);
            return {false, buf};
        }
    }
    return {true, ""};
}

void expectSingle(std::size_t h, std::size_t w, std::size_t srcExtra,
                  std::size_t dstExtra, int variant) {
    std::size_t srcStride = wordsForBits(w) + srcExtra;
    std::size_t dstStride = wordsForBits(h) + dstExtra;
    std::uint64_t pad = paddingFillFor(variant);
    auto result = runSingle(h, w, srcStride, dstStride,
                            0x9E3779B97F4A7C15ULL ^ (h * 131 + w * 17 + variant), pad);
    CHECK(result.equal);
    if (!result.equal) std::printf("  %s\n", result.detail.c_str());
}

void testEmptyMatrices() {
    // Empty matrices must not touch the destination at all.
    std::uint64_t sentinel = 0x123456789ABCDEF0ULL;
    auto dst = makeBuffer(8, sentinel);
    transpose(nullptr, dst.data(), 0, 10, 1, 1);
    transpose(nullptr, dst.data(), 10, 0, 1, 1);
    transpose(nullptr, dst.data(), 0, 0, 0, 0);
    for (auto v : dst) CHECK(v == sentinel);
}

void testBoundaryShapes() {
    // Sizes clustered around 64-bit word boundaries, square and non-square.
    const std::size_t sizes[] = {1, 2, 7, 8, 15, 16, 31, 32, 33,
                                  63, 64, 65, 96, 100, 127, 128, 129,
                                  192, 255, 256, 257};
    for (std::size_t h : sizes) {
        for (std::size_t w : sizes) {
            for (int variant = 0; variant < 3; ++variant) {
                expectSingle(h, w, 0, 0, variant);
            }
        }
    }
}

void testNonCompactStrides() {
    // Both source and destination carry extra words between rows.
    const std::size_t shapes[][2] = {
        {1, 1}, {1, 200}, {200, 1}, {3, 130}, {130, 3},
        {63, 65}, {65, 63}, {100, 200}, {200, 100}, {129, 257}};
    const std::size_t extras[] = {0, 1, 3, 7};
    for (const auto& shape : shapes) {
        for (std::size_t se : extras) {
            for (std::size_t de : extras) {
                expectSingle(shape[0], shape[1], se, de,
                             static_cast<int>(se * 4 + de));
            }
        }
    }
}

void testBatches() {
    const std::size_t shapes[][2] = {
        {1, 1}, {64, 64}, {65, 65}, {17, 200}, {200, 17}, {130, 3}, {3, 130}};
    for (const auto& shape : shapes) {
        std::size_t h = shape[0], w = shape[1];
        std::size_t srcStride = wordsForBits(w);
        std::size_t dstStride = wordsForBits(h);
        std::size_t batch = 5;
        std::uint64_t pad = 0xFFFFFFFFFFFFFFFFULL;

        Rng rng(0xBADC0FFEE0DDF00DULL ^ (h * 31 + w));
        std::vector<std::uint64_t> src(srcStride * h * batch);
        for (auto& v : src) v = rng.next();
        auto srcCopy = src;

        std::vector<std::uint64_t> actual(dstStride * w * batch, pad);
        transposeBatch(src.data(), actual.data(), h, w, batch);

        // Independently transpose each member; any cross-member state reuse
        // would show up as a mismatch.
        for (std::size_t b = 0; b < batch; ++b) {
            std::vector<std::uint64_t> expected(dstStride * w, pad);
            referenceTranspose(src.data() + b * srcStride * h, expected.data(),
                               h, w, srcStride, dstStride);
            for (std::size_t i = 0; i < expected.size(); ++i) {
                CHECK(actual[b * expected.size() + i] == expected[i]);
            }
        }
        CHECK(src == srcCopy); // source is read-only
    }
}

void testRandomizedFuzz() {
    Rng shapeRng(0x1234ABCD5678EF01ULL);
    for (int iter = 0; iter < 300; ++iter) {
        std::size_t h = 1 + shapeRng.next() % 320;
        std::size_t w = 1 + shapeRng.next() % 320;
        std::size_t srcExtra = shapeRng.next() % 4;
        std::size_t dstExtra = shapeRng.next() % 4;
        expectSingle(h, w, srcExtra, dstExtra, iter);
    }
}

void testExtremeShapes() {
    // Extremely narrow and extremely wide matrices keep identical semantics.
    const std::size_t narrowWide[][2] = {
        {1, 1}, {1, 63}, {1, 64}, {1, 65}, {1, 5000},
        {2, 5000}, {5000, 1}, {5000, 2}, {63, 4097}, {4097, 63}};
    for (const auto& shape : narrowWide) {
        for (int variant = 0; variant < 2; ++variant) {
            expectSingle(shape[0], shape[1], 2, 2, variant);
        }
    }
}

void testPaddingIsNotData() {
    // All-valid-zero matrix with garbage padding must transpose to zero valid
    // bits while destination padding stays untouched.
    std::size_t h = 77, w = 100;
    std::size_t srcStride = wordsForBits(w) + 2;
    std::size_t dstStride = wordsForBits(h) + 2;
    std::uint64_t pad = 0xAAAAAAAAAAAAAAAAULL;

    std::vector<std::uint64_t> src(srcStride * h, pad);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t k = 0; k < wordsForBits(w); ++k) {
            src[r * srcStride + k] = 0; // valid bits all zero
        }
    }
    std::vector<std::uint64_t> dst(dstStride * w, pad);
    transpose(src.data(), dst.data(), h, w, srcStride, dstStride);

    std::uint64_t hMask = (~std::uint64_t(0)) >> (64 - (h % 64));
    for (std::size_t row = 0; row < w; ++row) {
        for (std::size_t k = 0; k < wordsForBits(h); ++k) {
            std::uint64_t word = dst[row * dstStride + k];
            bool tail = (k + 1 == wordsForBits(h) && (h % 64) != 0);
            if (tail) {
                CHECK((word & hMask) == 0);                 // valid bits zero
                CHECK((word & ~hMask) == (pad & ~hMask));   // padding retained
            } else {
                CHECK(word == 0);
            }
        }
        for (std::size_t k = wordsForBits(h); k < dstStride; ++k) {
            CHECK(dst[row * dstStride + k] == pad); // stride gap untouched
        }
    }
}

void testInPlaceRoundTrip() {
    // Square matrix: transpose twice through the same buffer restores the
    // original valid bits. Uses a non-compact stride to stress gap handling.
    std::size_t n = 200;
    std::size_t stride = wordsForBits(n) + 3;
    std::uint64_t pad = 0xCCCCCCCCCCCCCCCCULL;
    Rng rng(0x5151515151515151ULL);

    auto original = makeSource(n, n, stride, rng, pad);
    auto buffer = original;
    std::vector<std::uint64_t> scratch(stride * n, pad);

    transpose(buffer.data(), scratch.data(), n, n, stride, stride);
    transpose(scratch.data(), buffer.data(), n, n, stride, stride);

    for (std::size_t i = 0; i < buffer.size(); ++i) {
        CHECK(buffer[i] == original[i]);
    }
}

} // namespace

int main() {
    testEmptyMatrices();
    testBoundaryShapes();
    testNonCompactStrides();
    testBatches();
    testRandomizedFuzz();
    testExtremeShapes();
    testPaddingIsNotData();
    testInPlaceRoundTrip();

    std::printf("checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
