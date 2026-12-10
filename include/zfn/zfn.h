/*
 * zfn - streaming Zstandard frame navigator.
 *
 * The library parses only Zstandard frame and skippable-frame boundaries.
 * It never decompresses block payloads, never buffers a whole stream, and
 * keeps all per-stream state in one fixed-size navigator object.
 */
#ifndef ZFN_H
#define ZFN_H

#include <stddef.h>
#include <stdint.h>

#ifndef ZFN_API
#define ZFN_API
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#define ZFN_VERSION_MAJOR 1
#define ZFN_VERSION_MINOR 0
#define ZFN_VERSION_PATCH 0

#define ZFN_MAGIC_ZSTD UINT32_C(0xFD2FB528)
#define ZFN_MAGIC_SKIPPABLE_BASE UINT32_C(0x184D2A50)
#define ZFN_MAGIC_SKIPPABLE_MASK UINT32_C(0xFFFFFFF0)

#define ZFN_BLOCK_HEADER_SIZE 3u
#define ZFN_FRAME_PREFIX_MAX 18u
#define ZFN_NAVIGATOR_LIMIT_BYTES (128u * 1024u)

typedef enum zfn_status {
    ZFN_OK = 0,
    ZFN_ERR_ARGUMENT = -1,
    ZFN_ERR_STATE = -2,
    ZFN_ERR_NOMEM = -3,
    ZFN_ERR_TRUNCATED = -4,
    ZFN_ERR_BAD_STREAM = -5
} zfn_status;

typedef enum zfn_record_kind {
    ZFN_RECORD_FRAME = 1,
    ZFN_RECORD_BAD_PACKET = 2
} zfn_record_kind;

typedef enum zfn_frame_kind {
    ZFN_KIND_ZSTD = 1,
    ZFN_KIND_SKIPPABLE = 2
} zfn_frame_kind;

typedef enum zfn_error_code {
    ZFN_ERROR_NONE = 0,
    ZFN_ERROR_INVALID_MAGIC = 1,
    ZFN_ERROR_TRUNCATED_MAGIC = 2,
    ZFN_ERROR_RESERVED_HEADER_BIT = 3,
    ZFN_ERROR_TRUNCATED_FRAME_HEADER = 4,
    ZFN_ERROR_TRUNCATED_BLOCK_HEADER = 5,
    ZFN_ERROR_RESERVED_BLOCK_TYPE = 6,
    ZFN_ERROR_TRUNCATED_BLOCK_PAYLOAD = 7,
    ZFN_ERROR_TRUNCATED_CHECKSUM = 8,
    ZFN_ERROR_TRUNCATED_SKIPPABLE_HEADER = 9,
    ZFN_ERROR_TRUNCATED_SKIPPABLE_DATA = 10
} zfn_error_code;

#define ZFN_FRAME_FLAG_EMPTY UINT32_C(1 << 0)
#define ZFN_FRAME_FLAG_DUPLICATE UINT32_C(1 << 1)
#define ZFN_FRAME_FLAG_RECOVERED UINT32_C(1 << 2)
#define ZFN_FRAME_FLAG_HAS_DICTIONARY_ID UINT32_C(1 << 3)
#define ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM UINT32_C(1 << 4)
#define ZFN_FRAME_FLAG_SINGLE_SEGMENT UINT32_C(1 << 5)
#define ZFN_FRAME_FLAG_HAS_CONTENT_SIZE UINT32_C(1 << 6)

typedef struct zfn_frame_info {
    uint64_t index;
    uint64_t start_offset;
    uint64_t end_offset;
    uint64_t length;
    zfn_frame_kind kind;
    uint32_t flags;

    uint8_t frame_header_descriptor;
    uint8_t dictionary_id_flag;
    uint8_t content_size_flag;
    uint8_t content_checksum_flag;
    uint8_t single_segment_flag;
    uint8_t window_log;

    uint64_t window_size;
    uint64_t content_size;
    uint32_t dictionary_id;
    uint32_t content_checksum;

    uint64_t block_count;
    uint64_t raw_block_count;
    uint64_t rle_block_count;
    uint64_t compressed_block_count;
    uint64_t encoded_block_payload_bytes;
    uint64_t skippable_payload_size;

    uint64_t fingerprint;
    uint64_t duplicate_of_index;
} zfn_frame_info;

typedef struct zfn_bad_packet_info {
    uint64_t index;
    uint64_t start_offset;
    uint64_t end_offset;
    uint64_t error_offset;
    uint64_t rejected_candidates;
    uint64_t next_frame_index;
    zfn_error_code code;
    const char *reason;
} zfn_bad_packet_info;

typedef struct zfn_event {
    uint64_t sequence;
    zfn_record_kind kind;
    union {
        zfn_frame_info frame;
        zfn_bad_packet_info bad_packet;
    } record;
} zfn_event;

typedef void (*zfn_event_callback)(void *user_data, const zfn_event *event);

typedef struct zfn_options {
    zfn_event_callback on_event;
    void *user_data;
    int detect_duplicates;
    int validate_reserved_header_bits;
} zfn_options;

typedef struct zfn_stats {
    uint64_t bytes_fed;
    uint64_t event_count;
    uint64_t frame_count;
    uint64_t zstd_frame_count;
    uint64_t skippable_frame_count;
    uint64_t bad_packet_count;
    uint64_t recovered_bad_packet_count;
    uint64_t empty_frame_count;
    uint64_t duplicate_frame_count;
    uint64_t block_count;
} zfn_stats;

typedef struct zfn_navigator zfn_navigator;

ZFN_API void zfn_options_default(zfn_options *options);
ZFN_API zfn_navigator *zfn_create(const zfn_options *options);
ZFN_API void zfn_destroy(zfn_navigator *navigator);

ZFN_API zfn_status zfn_feed(zfn_navigator *navigator, const void *data, size_t length);
ZFN_API zfn_status zfn_finish(zfn_navigator *navigator);
ZFN_API void zfn_reset(zfn_navigator *navigator);

ZFN_API const char *zfn_status_name(zfn_status status);
ZFN_API const char *zfn_error_name(zfn_error_code code);
ZFN_API size_t zfn_navigator_size(void);
ZFN_API void zfn_stats_get(const zfn_navigator *navigator, zfn_stats *stats);
ZFN_API uint64_t zfn_bytes_fed(const zfn_navigator *navigator);
ZFN_API int zfn_has_bad_packet(const zfn_navigator *navigator);

ZFN_API zfn_status zfn_scan_buffer(const void *data, size_t length, const zfn_options *options);

#if defined(__cplusplus)
}
#endif

#endif
