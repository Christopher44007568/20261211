#ifndef ZFN_XXH64_H
#define ZFN_XXH64_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct zfn_xxh64 {
    uint64_t total_length;
    uint64_t lane1;
    uint64_t lane2;
    uint64_t lane3;
    uint64_t lane4;
    uint8_t buffer[32];
    size_t buffer_length;
} zfn_xxh64;

static inline uint64_t zfn_xxh_rotl64(uint64_t value, unsigned int shift) {
    return (value << shift) | (value >> (64u - shift));
}

static inline uint64_t zfn_xxh_read_le64(const uint8_t *p) {
    uint64_t value = 0;
    for (unsigned int i = 0; i < 8; ++i) {
        value |= (uint64_t)p[i] << (8u * i);
    }
    return value;
}

static inline uint32_t zfn_xxh_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t zfn_xxh_round(uint64_t accumulator, uint64_t input) {
    const uint64_t prime1 = UINT64_C(0x9E3779B185EBCA87);
    const uint64_t prime2 = UINT64_C(0xC2B2AE3D27D4EB4F);
    const uint64_t prime3 = UINT64_C(0x165667B19E3779F9);
    (void)prime3;
    accumulator += input * prime2;
    accumulator = zfn_xxh_rotl64(accumulator, 31);
    accumulator *= prime1;
    return accumulator;
}

static inline uint64_t zfn_xxh_merge_round(uint64_t accumulator, uint64_t lane) {
    const uint64_t prime1 = UINT64_C(0x9E3779B185EBCA87);
    const uint64_t prime4 = UINT64_C(0x85EBCA77C2B2AE63);
    lane = zfn_xxh_round(0, lane);
    accumulator ^= lane;
    return accumulator * prime1 + prime4;
}

static inline void zfn_xxh64_init(zfn_xxh64 *hash, uint64_t seed) {
    const uint64_t prime1 = UINT64_C(0x9E3779B185EBCA87);
    const uint64_t prime2 = UINT64_C(0xC2B2AE3D27D4EB4F);
    hash->total_length = 0;
    hash->lane1 = seed + prime1 + prime2;
    hash->lane2 = seed + prime2;
    hash->lane3 = seed;
    hash->lane4 = seed - prime1;
    hash->buffer_length = 0;
}

static inline void zfn_xxh64_update(zfn_xxh64 *hash, const void *data, size_t length) {
    const uint8_t *p = (const uint8_t *)data;
    hash->total_length += length;

    if (hash->buffer_length + length < sizeof(hash->buffer)) {
        memcpy(hash->buffer + hash->buffer_length, p, length);
        hash->buffer_length += length;
        return;
    }

    if (hash->buffer_length != 0) {
        size_t needed = sizeof(hash->buffer) - hash->buffer_length;
        memcpy(hash->buffer + hash->buffer_length, p, needed);
        hash->lane1 = zfn_xxh_round(hash->lane1, zfn_xxh_read_le64(hash->buffer));
        hash->lane2 = zfn_xxh_round(hash->lane2, zfn_xxh_read_le64(hash->buffer + 8));
        hash->lane3 = zfn_xxh_round(hash->lane3, zfn_xxh_read_le64(hash->buffer + 16));
        hash->lane4 = zfn_xxh_round(hash->lane4, zfn_xxh_read_le64(hash->buffer + 24));
        p += needed;
        length -= needed;
        hash->buffer_length = 0;
    }

    while (length >= 32) {
        hash->lane1 = zfn_xxh_round(hash->lane1, zfn_xxh_read_le64(p));
        hash->lane2 = zfn_xxh_round(hash->lane2, zfn_xxh_read_le64(p + 8));
        hash->lane3 = zfn_xxh_round(hash->lane3, zfn_xxh_read_le64(p + 16));
        hash->lane4 = zfn_xxh_round(hash->lane4, zfn_xxh_read_le64(p + 24));
        p += 32;
        length -= 32;
    }

    if (length != 0) {
        memcpy(hash->buffer, p, length);
        hash->buffer_length = length;
    }
}

static inline uint64_t zfn_xxh64_digest(const zfn_xxh64 *hash) {
    const uint64_t prime1 = UINT64_C(0x9E3779B185EBCA87);
    const uint64_t prime2 = UINT64_C(0xC2B2AE3D27D4EB4F);
    const uint64_t prime3 = UINT64_C(0x165667B19E3779F9);
    const uint64_t prime5 = UINT64_C(0x27D4EB2F165667C5);
    uint64_t result;
    const uint8_t *p = hash->buffer;
    size_t remaining = hash->buffer_length;

    if (hash->total_length >= 32) {
        result = zfn_xxh_rotl64(hash->lane1, 1) +
                 zfn_xxh_rotl64(hash->lane2, 7) +
                 zfn_xxh_rotl64(hash->lane3, 12) +
                 zfn_xxh_rotl64(hash->lane4, 18);
        result = zfn_xxh_merge_round(result, hash->lane1);
        result = zfn_xxh_merge_round(result, hash->lane2);
        result = zfn_xxh_merge_round(result, hash->lane3);
        result = zfn_xxh_merge_round(result, hash->lane4);
    } else {
        result = prime5;
    }

    result += hash->total_length;

    while (remaining >= 8) {
        uint64_t lane = zfn_xxh_round(0, zfn_xxh_read_le64(p));
        result ^= lane;
        result = zfn_xxh_rotl64(result, 27) * prime1 + UINT64_C(0x85EBCA77C2B2AE63);
        p += 8;
        remaining -= 8;
    }
    if (remaining >= 4) {
        result ^= (uint64_t)zfn_xxh_read_le32(p) * prime1;
        result = zfn_xxh_rotl64(result, 23) * prime2 + prime3;
        p += 4;
        remaining -= 4;
    }
    while (remaining != 0) {
        result ^= (uint64_t)(*p) * prime5;
        result = zfn_xxh_rotl64(result, 11) * prime1;
        ++p;
        --remaining;
    }

    result ^= result >> 33;
    result *= prime2;
    result ^= result >> 29;
    result *= prime3;
    result ^= result >> 32;
    return result;
}

#endif
