#ifndef BITTRANSPOSE_BITTRANSPOSE_HPP
#define BITTRANSPOSE_BITTRANSPOSE_HPP

#include <cstddef>
#include <cstdint>

namespace bittranspose {

// Number of 64-bit words required to hold `bits` bits in a packed row.
inline std::size_t wordsForBits(std::size_t bits) noexcept {
    return (bits + 63u) / 64u;
}

// Transpose a 64x64 bit matrix held in 64 consecutive words (one word per
// source row). After the call, word c holds source column c, bit r of word c
// equals bit c of word r on entry. Pure register/scratch operation.
inline void transpose64x64InPlace(std::uint64_t* t) noexcept {
    constexpr std::uint64_t m1 = 0x5555555555555555ULL;
    constexpr std::uint64_t m2 = 0x3333333333333333ULL;
    constexpr std::uint64_t m4 = 0x0F0F0F0F0F0F0F0FULL;
    constexpr std::uint64_t m8 = 0x00FF00FF00FF00FFULL;
    constexpr std::uint64_t m16 = 0x0000FFFF0000FFFFULL;
    constexpr std::uint64_t m32 = 0x00000000FFFFFFFFULL;

    auto swapStage = [&](int span, std::uint64_t mask, int shift) {
        std::uint64_t highMask = mask << shift;
        for (int base = 0; base < 64; base += 2 * span) {
            for (int k = 0; k < span; ++k) {
                std::uint64_t x = t[base + k];
                std::uint64_t y = t[base + k + span];
                t[base + k] = (x & mask) | ((y & mask) << shift);
                t[base + k + span] = ((x & highMask) >> shift) | (y & highMask);
            }
        }
    };
    swapStage(1, m1, 1);
    swapStage(2, m2, 2);
    swapStage(4, m4, 4);
    swapStage(8, m8, 8);
    swapStage(16, m16, 16);
    swapStage(32, m32, 32);
}

// Out-of-place convenience wrapper around the in-place kernel.
inline void transpose64x64(const std::uint64_t* src, std::uint64_t* dst) noexcept {
    std::uint64_t t[64];
    for (int i = 0; i < 64; ++i) t[i] = src[i];
    transpose64x64InPlace(t);
    for (int i = 0; i < 64; ++i) dst[i] = t[i];
}

namespace detail {

inline std::uint64_t lowBitsMask(int bits) noexcept {
    return bits == 0 ? 0u : (~std::uint64_t(0) >> (64 - bits));
}

// Transpose one 64x64 source tile whose upper-left corner is
// (rowBase, colBase). Edge tiles may be shorter than 64 rows/columns.
// Valid destination bits are written only; padding bits pre-existing in
// destination tail words are preserved (transparent fill).
inline void transposeTile(const std::uint64_t* src, std::uint64_t* dst,
                          std::size_t height, std::size_t width,
                          std::size_t srcStrideWords, std::size_t dstStrideWords,
                          std::size_t rowBase, std::size_t colBase) noexcept {
    int rows = static_cast<int>(height - rowBase);
    if (rows > 64) rows = 64;
    int cols = static_cast<int>(width - colBase);
    if (cols > 64) cols = 64;

    std::uint64_t block[64];
    for (int i = 0; i < 64; ++i) {
        if (i < rows) {
            std::uint64_t word = src[(rowBase + i) * srcStrideWords + colBase / 64];
            block[i] = word >> (colBase % 64);
        } else {
            block[i] = 0; // virtual rows beyond the matrix read as zero
        }
    }

    transpose64x64InPlace(block);

    const bool fullRows = (rows == 64);
    const std::uint64_t rowMask = lowBitsMask(rows);

    for (int c = 0; c < cols; ++c) {
        std::size_t dstRow = colBase + c;
        std::uint64_t* dstWordPtr = dst + dstRow * dstStrideWords + rowBase / 64;

        if (fullRows) {
            *dstWordPtr = block[c];
        } else {
            // Merge so destination padding above `rows` keeps its old value.
            *dstWordPtr = (*dstWordPtr & ~rowMask) | (block[c] & rowMask);
        }
    }

    // Virtual source columns (cols < 64) never produce destination rows: the
    // write loop stops at `cols`, so zero-padded bits cannot leak as data.
}

} // namespace detail

// Transpose a single packed bit matrix.
//
// Each source row occupies `srcStrideWords` 64-bit words; row r bit c is bit
// (c % 64) of word src[r * srcStrideWords + c / 64]. The destination follows
// the same convention with `dstStrideWords`; its logical size is width x
// height. Padding bits in source and destination tail words are never treated
// as data and destination padding is preserved. No heap allocation is used.
inline void transpose(const std::uint64_t* src, std::uint64_t* dst,
                      std::size_t height, std::size_t width,
                      std::size_t srcStrideWords, std::size_t dstStrideWords) noexcept {
    if (height == 0 || width == 0) return;

    for (std::size_t colBase = 0; colBase < width; colBase += 64) {
        for (std::size_t rowBase = 0; rowBase < height; rowBase += 64) {
            detail::transposeTile(src, dst, height, width,
                                  srcStrideWords, dstStrideWords,
                                  rowBase, colBase);
        }
    }
}

// Compact-stride overload: rows are packed back to back with no extra words.
inline void transpose(const std::uint64_t* src, std::uint64_t* dst,
                      std::size_t height, std::size_t width) noexcept {
    transpose(src, dst, height, width,
              wordsForBits(width), wordsForBits(height));
}

// Transpose `batchCount` matrices stored contiguously, each of the same shape,
// using compact strides. Stateless: every matrix is handled independently, so
// no state leaks between batch members.
inline void transposeBatch(const std::uint64_t* src, std::uint64_t* dst,
                           std::size_t height, std::size_t width,
                           std::size_t batchCount) noexcept {
    if (height == 0 || width == 0) return;

    std::size_t srcStride = wordsForBits(width);
    std::size_t dstStride = wordsForBits(height);
    std::size_t srcMatrixWords = srcStride * height;
    std::size_t dstMatrixWords = dstStride * width;

    for (std::size_t b = 0; b < batchCount; ++b) {
        transpose(src + b * srcMatrixWords, dst + b * dstMatrixWords,
                  height, width, srcStride, dstStride);
    }
}

} // namespace bittranspose

#endif // BITTRANSPOSE_BITTRANSPOSE_HPP
