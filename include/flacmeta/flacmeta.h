#ifndef FLACMETA_FLACMETA_H
#define FLACMETA_FLACMETA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLACMETA_STATE_LIMIT_BYTES ((size_t)64 * 1024)

typedef enum flac_status {
    FLAC_OK = 0,
    FLAC_ERR_INVALID_ARGUMENT = 1,
    FLAC_ERR_INVALID_MAGIC = 2,
    FLAC_ERR_TRUNCATED_STREAM = 3,
    FLAC_ERR_BLOCK_LENGTH_OUT_OF_BOUNDS = 4,
    FLAC_ERR_INVALID_STREAMINFO_LENGTH = 5,
    FLAC_ERR_FIRST_BLOCK_NOT_STREAMINFO = 6,
    FLAC_ERR_DUPLICATE_STREAMINFO = 7,
    FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS = 8,
    FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS = 9,
    FLAC_ERR_INDEX_OUT_OF_BOUNDS = 10,
    FLAC_ERR_DUPLICATE_LAST_BLOCK = 11,
    FLAC_ERR_MISSING_LAST_BLOCK = 12,
    FLAC_ERR_TRAILING_METADATA = 13,
    FLAC_ERR_INVALID_BLOCK_HEADER = 14,
    FLAC_ERR_NOMEM = 15,
    FLAC_ERR_CALLBACK = 16,
    FLAC_ERR_INTERNAL = 17
} flac_status_t;

const char *flac_status_name(flac_status_t status);
const char *flac_status_description(flac_status_t status);

typedef struct flac_error {
    flac_status_t code;
    uint64_t offset;
    char message[192];
} flac_error_t;

typedef struct flac_block_info {
    uint8_t type;
    bool last;
    uint32_t declared_length;
    uint64_t header_offset;
    uint64_t body_offset;
    uint64_t end_offset;
} flac_block_info_t;

typedef struct flac_streaminfo {
    uint16_t min_block_size;
    uint16_t max_block_size;
    uint32_t min_frame_size;
    uint32_t max_frame_size;
    uint32_t sample_rate;
    uint8_t channels;
    uint8_t bits_per_sample;
    uint64_t total_samples;
    uint8_t md5[16];
} flac_streaminfo_t;

typedef struct flac_picture_info {
    uint32_t picture_type;

    const uint8_t *mime;
    size_t mime_length;
    uint64_t mime_offset;

    const uint8_t *description;
    size_t description_length;
    uint64_t description_offset;

    uint32_t width;
    uint32_t height;
    uint32_t color_depth;
    uint32_t colors_used;
    uint32_t image_length;

    uint64_t picture_type_offset;
    uint64_t mime_length_offset;
    uint64_t description_length_offset;
    uint64_t width_offset;
    uint64_t height_offset;
    uint64_t color_depth_offset;
    uint64_t colors_used_offset;
    uint64_t image_length_offset;
    uint64_t image_data_offset;
} flac_picture_info_t;

typedef struct flac_parser flac_parser_t;

typedef struct flac_sink {
    void *user_data;

    int (*on_magic)(void *user_data, uint64_t offset);
    int (*on_block_header)(void *user_data, const flac_block_info_t *block);
    int (*on_streaminfo)(void *user_data,
                          const flac_block_info_t *block,
                          const flac_streaminfo_t *info);
    int (*on_vorbis_vendor)(void *user_data,
                            const flac_block_info_t *block,
                            const uint8_t *text,
                            size_t length,
                            uint64_t offset);
    int (*on_vorbis_comment)(void *user_data,
                             const flac_block_info_t *block,
                             uint32_t index,
                             const uint8_t *text,
                             size_t length,
                             uint64_t offset);
    int (*on_picture)(void *user_data,
                      const flac_block_info_t *block,
                      const flac_picture_info_t *picture);
    int (*on_block_end)(void *user_data, const flac_block_info_t *block);
    int (*on_complete)(void *user_data, uint64_t metadata_end_offset);
} flac_sink_t;

typedef struct flac_options {
    /*
     * When true, every byte after the block carrying the last flag is part of
     * the same metadata fragment stream and is therefore rejected. Set this
     * to false when parsing a complete FLAC file whose audio frames follow
     * the metadata region.
     */
    bool strict_metadata_eof;

    /* FLAC requires block zero to be STREAMINFO and to occur exactly once. */
    bool require_streaminfo_first;
} flac_options_t;

void flac_options_default(flac_options_t *options);

flac_parser_t *flac_parser_create(const flac_options_t *options,
                                 const flac_sink_t *sink);

flac_status_t flac_parser_feed(flac_parser_t *parser,
                              const uint8_t *data,
                              size_t length);

flac_status_t flac_parser_finish(flac_parser_t *parser);

void flac_parser_destroy(flac_parser_t *parser);

const flac_error_t *flac_parser_error(const flac_parser_t *parser);
uint64_t flac_parser_offset(const flac_parser_t *parser);
bool flac_parser_complete(const flac_parser_t *parser);
size_t flac_parser_state_bytes(void);

#ifdef __cplusplus
}
#endif

#endif
