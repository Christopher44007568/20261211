#include "flacmeta/flacmeta.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FLAC_MAGIC_BYTES 4
#define FLAC_BLOCK_HEADER_BYTES 4
#define FLAC_STREAMINFO_BODY_BYTES 34
#define FLAC_MAX_BLOCK_LENGTH UINT32_C(0x00FFFFFF)

typedef struct string_buffer {
    uint8_t *data;
    size_t length;
    size_t capacity;
} string_buffer_t;

typedef enum parser_phase {
    PHASE_MAGIC = 0,
    PHASE_HEADER,
    PHASE_BODY,
    PHASE_DONE
} parser_phase_t;

typedef enum body_state {
    BODY_SKIP = 0,
    BODY_STREAMINFO,

    BODY_VC_VENDOR_LENGTH,
    BODY_VC_VENDOR_DATA,
    BODY_VC_COMMENT_COUNT,
    BODY_VC_COMMENT_LENGTH,
    BODY_VC_COMMENT_DATA,

    BODY_PIC_TYPE,
    BODY_PIC_MIME_LENGTH,
    BODY_PIC_MIME_DATA,
    BODY_PIC_DESCRIPTION_LENGTH,
    BODY_PIC_DESCRIPTION_DATA,
    BODY_PIC_WIDTH,
    BODY_PIC_HEIGHT,
    BODY_PIC_COLOR_DEPTH,
    BODY_PIC_COLORS_USED,
    BODY_PIC_IMAGE_LENGTH,
    BODY_PIC_IMAGE_DATA
} body_state_t;

struct flac_parser {
    flac_options_t options;
    flac_sink_t sink;
    flac_error_t error;

    uint64_t offset;
    parser_phase_t phase;
    body_state_t body_state;

    uint8_t magic_have;

    uint8_t header[FLAC_BLOCK_HEADER_BYTES];
    uint8_t header_have;
    uint64_t header_offset;
    flac_block_info_t block;
    uint64_t body_remaining;

    bool saw_block;
    bool saw_streaminfo;
    bool saw_last_block;
    bool complete;

    uint8_t u32_bytes[4];
    uint8_t u32_count;
    bool u32_big_endian;
    uint64_t u32_offset;
    uint32_t u32_value;

    uint8_t streaminfo_bytes[FLAC_STREAMINFO_BODY_BYTES];
    uint8_t streaminfo_have;

    uint64_t string_offset;
    size_t string_remaining;
    string_buffer_t current_string;
    string_buffer_t picture_mime;
    string_buffer_t picture_description;

    uint32_t comment_count;
    uint32_t comment_index;

    flac_picture_info_t picture;
};

const char *flac_status_name(flac_status_t status) {
    switch (status) {
    case FLAC_OK:
        return "OK";
    case FLAC_ERR_INVALID_ARGUMENT:
        return "InvalidArgument";
    case FLAC_ERR_INVALID_MAGIC:
        return "InvalidMagic";
    case FLAC_ERR_TRUNCATED_STREAM:
        return "TruncatedStream";
    case FLAC_ERR_BLOCK_LENGTH_OUT_OF_BOUNDS:
        return "BlockLengthOutOfBounds";
    case FLAC_ERR_INVALID_STREAMINFO_LENGTH:
        return "InvalidStreaminfoLength";
    case FLAC_ERR_FIRST_BLOCK_NOT_STREAMINFO:
        return "FirstBlockNotStreaminfo";
    case FLAC_ERR_DUPLICATE_STREAMINFO:
        return "DuplicateStreaminfo";
    case FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS:
        return "VorbisLengthOutOfBounds";
    case FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS:
        return "PictureLengthOutOfBounds";
    case FLAC_ERR_INDEX_OUT_OF_BOUNDS:
        return "IndexOutOfBounds";
    case FLAC_ERR_DUPLICATE_LAST_BLOCK:
        return "DuplicateLastBlock";
    case FLAC_ERR_MISSING_LAST_BLOCK:
        return "MissingLastBlock";
    case FLAC_ERR_TRAILING_METADATA:
        return "TrailingMetadata";
    case FLAC_ERR_INVALID_BLOCK_HEADER:
        return "InvalidBlockHeader";
    case FLAC_ERR_NOMEM:
        return "OutOfMemory";
    case FLAC_ERR_CALLBACK:
        return "SinkCallbackFailed";
    case FLAC_ERR_INTERNAL:
        return "InternalError";
    }
    return "UnknownStatus";
}

const char *flac_status_description(flac_status_t status) {
    switch (status) {
    case FLAC_OK:
        return "metadata parsed successfully";
    case FLAC_ERR_INVALID_ARGUMENT:
        return "invalid parser argument";
    case FLAC_ERR_INVALID_MAGIC:
        return "input does not begin with the FLAC magic fLaC";
    case FLAC_ERR_TRUNCATED_STREAM:
        return "metadata stream ended in the middle of a header or fixed field";
    case FLAC_ERR_BLOCK_LENGTH_OUT_OF_BOUNDS:
        return "declared block or nested length extends beyond available bytes";
    case FLAC_ERR_INVALID_STREAMINFO_LENGTH:
        return "STREAMINFO block body must be exactly 34 bytes";
    case FLAC_ERR_FIRST_BLOCK_NOT_STREAMINFO:
        return "the first metadata block must be STREAMINFO";
    case FLAC_ERR_DUPLICATE_STREAMINFO:
        return "STREAMINFO may appear only once";
    case FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS:
        return "Vorbis comment length or count exceeds its block boundary";
    case FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS:
        return "picture field or image length exceeds its block boundary";
    case FLAC_ERR_INDEX_OUT_OF_BOUNDS:
        return "comment count or index is outside the declared block";
    case FLAC_ERR_DUPLICATE_LAST_BLOCK:
        return "a metadata block follows a block with the last-block flag";
    case FLAC_ERR_MISSING_LAST_BLOCK:
        return "no metadata block carried the last-block flag";
    case FLAC_ERR_TRAILING_METADATA:
        return "unexpected bytes remain after the final metadata block";
    case FLAC_ERR_INVALID_BLOCK_HEADER:
        return "block header is invalid";
    case FLAC_ERR_NOMEM:
        return "memory allocation failed";
    case FLAC_ERR_CALLBACK:
        return "metadata sink callback returned an error";
    case FLAC_ERR_INTERNAL:
        return "internal parser error";
    }
    return "unknown parser status";
}

void flac_options_default(flac_options_t *options) {
    if (options == NULL) {
        return;
    }
    options->strict_metadata_eof = true;
    options->require_streaminfo_first = true;
}

flac_parser_t *flac_parser_create(const flac_options_t *options,
                                 const flac_sink_t *sink) {
    flac_parser_t *parser = calloc(1, sizeof(*parser));
    if (parser == NULL) {
        return NULL;
    }

    flac_options_default(&parser->options);
    if (options != NULL) {
        parser->options = *options;
    }
    if (sink != NULL) {
        parser->sink = *sink;
    }

    parser->error.code = FLAC_OK;
    parser->phase = PHASE_MAGIC;
    parser->body_state = BODY_SKIP;
    return parser;
}

const flac_error_t *flac_parser_error(const flac_parser_t *parser) {
    if (parser == NULL) {
        return NULL;
    }
    return &parser->error;
}

uint64_t flac_parser_offset(const flac_parser_t *parser) {
    return parser == NULL ? 0 : parser->offset;
}

bool flac_parser_complete(const flac_parser_t *parser) {
    return parser != NULL && parser->saw_last_block &&
           parser->error.code == FLAC_OK;
}

size_t flac_parser_state_bytes(void) {
    return sizeof(flac_parser_t);
}

static flac_status_t set_error(flac_parser_t *parser,
                              flac_status_t code,
                              uint64_t offset,
                              const char *format,
                              ...) {
    parser->error.code = code;
    parser->error.offset = offset;

    va_list arguments;
    va_start(arguments, format);
    (void)vsnprintf(parser->error.message, sizeof(parser->error.message),
                    format, arguments);
    va_end(arguments);
    return code;
}

static void string_buffer_reset(string_buffer_t *buffer) {
    buffer->length = 0;
    if (buffer->data != NULL) {
        buffer->data[0] = '\0';
    }
}

static void string_buffer_free(string_buffer_t *buffer) {
    free(buffer->data);
    buffer->data = NULL;
    buffer->length = 0;
    buffer->capacity = 0;
}

static flac_status_t string_buffer_append(string_buffer_t *buffer,
                                         const uint8_t *bytes,
                                         size_t length) {
    if (length == 0) {
        return FLAC_OK;
    }
    if (buffer->length > SIZE_MAX - length - 1) {
        return FLAC_ERR_NOMEM;
    }

    size_t required = buffer->length + length + 1;
    if (required > buffer->capacity) {
        size_t capacity = buffer->capacity == 0 ? 64 : buffer->capacity;
        while (capacity < required) {
            if (capacity > SIZE_MAX / 2) {
                capacity = required;
                break;
            }
            capacity *= 2;
        }

        uint8_t *resized = realloc(buffer->data, capacity);
        if (resized == NULL) {
            return FLAC_ERR_NOMEM;
        }
        buffer->data = resized;
        buffer->capacity = capacity;
    }

    memcpy(buffer->data + buffer->length, bytes, length);
    buffer->length += length;
    buffer->data[buffer->length] = '\0';
    return FLAC_OK;
}

static uint32_t read_be32(const uint8_t bytes[4]) {
    return ((uint32_t)bytes[0] << 24) |
           ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) |
           (uint32_t)bytes[3];
}

static uint32_t read_le32(const uint8_t bytes[4]) {
    return (uint32_t)bytes[0] |
           ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) |
           ((uint32_t)bytes[3] << 24);
}

static uint16_t read_be16(const uint8_t bytes[2]) {
    return (uint16_t)(((uint16_t)bytes[0] << 8) | bytes[1]);
}

static uint64_t read_be64(const uint8_t bytes[8]) {
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i) {
        value = (value << 8) | bytes[i];
    }
    return value;
}

static void begin_u32(flac_parser_t *parser, bool big_endian) {
    parser->u32_count = 0;
    parser->u32_big_endian = big_endian;
    parser->u32_offset = parser->offset;
    parser->u32_value = 0;
}

static bool u32_assemble(flac_parser_t *parser, uint8_t byte) {
    parser->u32_bytes[parser->u32_count++] = byte;
    if (parser->u32_count < 4) {
        return false;
    }
    parser->u32_value = parser->u32_big_endian
                             ? read_be32(parser->u32_bytes)
                             : read_le32(parser->u32_bytes);
    parser->u32_count = 0;
    return true;
}

static flac_status_t sink_block_header(flac_parser_t *parser,
                                       const flac_block_info_t *block) {
    if (parser->sink.on_block_header == NULL) {
        return FLAC_OK;
    }
    int result = parser->sink.on_block_header(parser->sink.user_data, block);
    if (result == 0) {
        return FLAC_OK;
    }
    return set_error(parser, FLAC_ERR_CALLBACK, parser->offset,
                      "block header sink returned %d", result);
}

static flac_status_t sink_block_end(flac_parser_t *parser,
                                   const flac_block_info_t *block) {
    if (parser->sink.on_block_end == NULL) {
        return FLAC_OK;
    }
    int result = parser->sink.on_block_end(parser->sink.user_data, block);
    if (result == 0) {
        return FLAC_OK;
    }
    return set_error(parser, FLAC_ERR_CALLBACK, parser->offset,
                      "block end sink returned %d", result);
}

static flac_status_t complete_block(flac_parser_t *parser) {
    const flac_block_info_t block = parser->block;

    flac_status_t status = sink_block_end(parser, &block);
    if (status != FLAC_OK) {
        return status;
    }

    if (block.type == 6) {
        string_buffer_reset(&parser->picture_mime);
        string_buffer_reset(&parser->picture_description);
        memset(&parser->picture, 0, sizeof(parser->picture));
    }

    parser->block = (flac_block_info_t){0};
    parser->body_state = BODY_SKIP;

    if (block.last) {
        parser->saw_last_block = true;
        parser->complete = true;
        if (parser->options.strict_metadata_eof) {
            parser->phase = PHASE_HEADER;
            parser->header_have = 0;
        } else {
            parser->phase = PHASE_DONE;
        }

        if (parser->sink.on_complete != NULL) {
            int result = parser->sink.on_complete(parser->sink.user_data,
                                                  block.end_offset);
            if (result != 0) {
                return set_error(parser, FLAC_ERR_CALLBACK, parser->offset,
                                 "complete sink returned %d", result);
            }
        }
    } else {
        parser->phase = PHASE_HEADER;
        parser->header_have = 0;
    }
    return FLAC_OK;
}

static flac_status_t start_block_header(flac_parser_t *parser,
                                        const flac_block_info_t *block) {
    if (parser->saw_last_block) {
        return set_error(parser, FLAC_ERR_DUPLICATE_LAST_BLOCK,
                         block->header_offset,
                         "block type %u at offset %llu follows last-block marker",
                         block->type,
                         (unsigned long long)block->header_offset);
    }

    if (!parser->saw_block && parser->options.require_streaminfo_first &&
        block->type != 0) {
        return set_error(parser, FLAC_ERR_FIRST_BLOCK_NOT_STREAMINFO,
                         block->header_offset,
                         "first block type is %u, expected STREAMINFO (0)",
                         block->type);
    }

    if (block->type == 0 && parser->saw_streaminfo) {
        return set_error(parser, FLAC_ERR_DUPLICATE_STREAMINFO,
                         block->header_offset,
                         "duplicate STREAMINFO block at offset %llu",
                         (unsigned long long)block->header_offset);
    }

    parser->saw_block = true;
    if (block->type == 0) {
        parser->saw_streaminfo = true;
    }
    parser->block = *block;
    parser->body_remaining = block->declared_length;
    parser->streaminfo_have = 0;
    parser->comment_count = 0;
    parser->comment_index = 0;
    parser->u32_count = 0;
    parser->string_remaining = 0;

    flac_status_t status = sink_block_header(parser, block);
    if (status != FLAC_OK) {
        return status;
    }

    switch (block->type) {
    case 0:
        if (block->declared_length != FLAC_STREAMINFO_BODY_BYTES) {
            return set_error(
                parser, FLAC_ERR_INVALID_STREAMINFO_LENGTH,
                block->header_offset + 1,
                "STREAMINFO length field is %u, expected 34",
                block->declared_length);
        }
        parser->body_state = BODY_STREAMINFO;
        break;

    case 4:
        string_buffer_reset(&parser->current_string);
        begin_u32(parser, false);
        parser->body_state = BODY_VC_VENDOR_LENGTH;
        break;

    case 6:
        string_buffer_reset(&parser->picture_mime);
        string_buffer_reset(&parser->picture_description);
        memset(&parser->picture, 0, sizeof(parser->picture));
        begin_u32(parser, true);
        parser->body_state = BODY_PIC_TYPE;
        break;

    default:
        /*
         * Padding, application, seek table, cue sheet, reserved types and
         * unknown future types are all delimited solely by the 24-bit length.
         */
        parser->body_state = BODY_SKIP;
        break;
    }

    return FLAC_OK;
}

static void decode_streaminfo(const uint8_t bytes[FLAC_STREAMINFO_BODY_BYTES],
                              flac_streaminfo_t *info) {
    memset(info, 0, sizeof(*info));
    info->min_block_size = read_be16(bytes + 0);
    info->max_block_size = read_be16(bytes + 2);
    info->min_frame_size = ((uint32_t)bytes[4] << 16) |
                           ((uint32_t)bytes[5] << 8) | bytes[6];
    info->max_frame_size = ((uint32_t)bytes[7] << 16) |
                           ((uint32_t)bytes[8] << 8) | bytes[9];

    uint64_t packed = read_be64(bytes + 10);
    info->sample_rate = (uint32_t)(packed >> 44);
    info->channels = (uint8_t)(((packed >> 41) & UINT64_C(0x7)) + 1);
    info->bits_per_sample = (uint8_t)(((packed >> 36) & UINT64_C(0x1F)) + 1);
    info->total_samples = packed & ((UINT64_C(1) << 36) - 1);
    memcpy(info->md5, bytes + 18, sizeof(info->md5));
}

static flac_status_t consume_payload_run(flac_parser_t *parser,
                                         const uint8_t **position,
                                         const uint8_t *end,
                                         size_t *remaining,
                                         string_buffer_t *destination) {
    const uint8_t *start = *position;
    size_t available = (size_t)(end - start);
    size_t take = *remaining < available ? *remaining : available;

    if (destination != NULL) {
        flac_status_t status = string_buffer_append(destination, start, take);
        if (status != FLAC_OK) {
            return set_error(parser, status, parser->offset,
                             "out of memory while assembling metadata string");
        }
    }

    *position = start + take;
    parser->offset += take;
    parser->body_remaining -= take;
    *remaining -= take;
    return FLAC_OK;
}

static flac_status_t emit_vorbis_vendor(flac_parser_t *parser,
                                        const flac_block_info_t *block) {
    if (parser->sink.on_vorbis_vendor == NULL) {
        return FLAC_OK;
    }
    int result = parser->sink.on_vorbis_vendor(
        parser->sink.user_data, block, parser->current_string.data,
        parser->current_string.length, parser->string_offset);
    if (result == 0) {
        return FLAC_OK;
    }
    return set_error(parser, FLAC_ERR_CALLBACK, parser->offset,
                     "Vorbis vendor sink returned %d", result);
}

static flac_status_t emit_vorbis_comment(flac_parser_t *parser,
                                         const flac_block_info_t *block) {
    if (parser->sink.on_vorbis_comment == NULL) {
        return FLAC_OK;
    }
    int result = parser->sink.on_vorbis_comment(
        parser->sink.user_data, block, parser->comment_index,
        parser->current_string.data, parser->current_string.length,
        parser->string_offset);
    if (result == 0) {
        return FLAC_OK;
    }
    return set_error(parser, FLAC_ERR_CALLBACK, parser->offset,
                     "Vorbis comment sink returned %d", result);
}

static flac_status_t emit_picture(flac_parser_t *parser,
                                  const flac_block_info_t *block) {
    parser->picture.mime = parser->picture_mime.data;
    parser->picture.description = parser->picture_description.data;

    if (parser->sink.on_picture == NULL) {
        return FLAC_OK;
    }
    int result = parser->sink.on_picture(parser->sink.user_data, block,
                                         &parser->picture);
    if (result == 0) {
        return FLAC_OK;
    }
    return set_error(parser, FLAC_ERR_CALLBACK, parser->offset,
                     "picture sink returned %d", result);
}

flac_status_t flac_parser_feed(flac_parser_t *parser,
                              const uint8_t *data,
                              size_t length) {
    if (parser == NULL) {
        return FLAC_ERR_INVALID_ARGUMENT;
    }
    if (length == 0) {
        return FLAC_OK;
    }
    if (data == NULL) {
        return set_error(parser, FLAC_ERR_INVALID_ARGUMENT, parser->offset,
                         "feed data pointer is NULL");
    }
    if (parser->error.code != FLAC_OK) {
        return parser->error.code;
    }

    const uint8_t *position = data;
    const uint8_t *end = data + length;

    while (position < end) {
        switch (parser->phase) {
        case PHASE_MAGIC: {
            static const uint8_t expected_magic[FLAC_MAGIC_BYTES] = {
                0x66, 0x4C, 0x61, 0x43};
            uint8_t byte = *position;
            uint64_t byte_offset = parser->offset;
            ++position;
            ++parser->offset;

            if (byte != expected_magic[parser->magic_have]) {
                return set_error(parser, FLAC_ERR_INVALID_MAGIC, byte_offset,
                                 "expected FLAC magic byte 0x%02X at offset %llu",
                                 expected_magic[parser->magic_have],
                                 (unsigned long long)byte_offset);
            }

            ++parser->magic_have;
            if (parser->magic_have == FLAC_MAGIC_BYTES) {
                if (parser->sink.on_magic != NULL) {
                    int result = parser->sink.on_magic(parser->sink.user_data,
                                                       0);
                    if (result != 0) {
                        return set_error(parser, FLAC_ERR_CALLBACK,
                                         parser->offset,
                                         "magic sink returned %d", result);
                    }
                }
                parser->phase = PHASE_HEADER;
                parser->header_have = 0;
            }
            break;
        }

        case PHASE_HEADER: {
            uint8_t byte = *position;
            ++position;
            ++parser->offset;

            if (parser->header_have == 0) {
                parser->header_offset = parser->offset - 1;
            }
            parser->header[parser->header_have++] = byte;
            if (parser->header_have < FLAC_BLOCK_HEADER_BYTES) {
                break;
            }

            flac_block_info_t block;
            memset(&block, 0, sizeof(block));
            block.type = (uint8_t)(parser->header[0] & 0x7F);
            block.last = (parser->header[0] & 0x80) != 0;
            block.declared_length =
                ((uint32_t)parser->header[1] << 16) |
                ((uint32_t)parser->header[2] << 8) |
                (uint32_t)parser->header[3];
            block.header_offset = parser->header_offset;
            block.body_offset = parser->offset;
            block.end_offset = parser->offset + block.declared_length;

            flac_status_t status = start_block_header(parser, &block);
            if (status != FLAC_OK) {
                return status;
            }
            if (parser->body_state == BODY_SKIP &&
                block.declared_length == 0) {
                status = complete_block(parser);
                if (status != FLAC_OK) {
                    return status;
                }
            } else {
                parser->phase = PHASE_BODY;
            }
            break;
        }

        case PHASE_BODY: {
            switch (parser->body_state) {
            case BODY_SKIP: {
                size_t available = (size_t)(end - position);
                size_t take = parser->body_remaining < available
                                  ? (size_t)parser->body_remaining
                                  : available;
                position += take;
                parser->offset += take;
                parser->body_remaining -= take;
                if (parser->body_remaining == 0) {
                    flac_status_t status = complete_block(parser);
                    if (status != FLAC_OK) {
                        return status;
                    }
                }
                break;
            }

            case BODY_STREAMINFO: {
                uint8_t byte = *position;
                ++position;
                ++parser->offset;
                --parser->body_remaining;

                parser->streaminfo_bytes[parser->streaminfo_have++] = byte;
                if (parser->streaminfo_have ==
                    FLAC_STREAMINFO_BODY_BYTES) {
                    flac_streaminfo_t info;
                    decode_streaminfo(parser->streaminfo_bytes, &info);
                    if (parser->sink.on_streaminfo != NULL) {
                        int result = parser->sink.on_streaminfo(
                            parser->sink.user_data, &parser->block, &info);
                        if (result != 0) {
                            return set_error(parser, FLAC_ERR_CALLBACK,
                                             parser->offset,
                                             "STREAMINFO sink returned %d",
                                             result);
                        }
                    }
                    flac_status_t status = complete_block(parser);
                    if (status != FLAC_OK) {
                        return status;
                    }
                }
                break;
            }

            case BODY_VC_VENDOR_LENGTH:
            case BODY_VC_COMMENT_COUNT:
            case BODY_VC_COMMENT_LENGTH:
            case BODY_PIC_TYPE:
            case BODY_PIC_MIME_LENGTH:
            case BODY_PIC_DESCRIPTION_LENGTH:
            case BODY_PIC_WIDTH:
            case BODY_PIC_HEIGHT:
            case BODY_PIC_COLOR_DEPTH:
            case BODY_PIC_COLORS_USED:
            case BODY_PIC_IMAGE_LENGTH: {
                uint8_t byte = *position;
                ++position;
                ++parser->offset;
                --parser->body_remaining;

                if (!u32_assemble(parser, byte)) {
                    break;
                }

                uint32_t value = parser->u32_value;
                uint64_t field_offset = parser->u32_offset;

                switch (parser->body_state) {
                case BODY_VC_VENDOR_LENGTH:
                    if ((uint64_t)value > parser->body_remaining) {
                        return set_error(
                            parser, FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS,
                            field_offset,
                            "Vorbis vendor length %u exceeds %llu body bytes",
                            value,
                            (unsigned long long)parser->body_remaining);
                    }
                    string_buffer_reset(&parser->current_string);
                    parser->string_offset = parser->offset;
                    parser->string_remaining = value;
                    parser->body_state = BODY_VC_VENDOR_DATA;
                    break;

                case BODY_VC_COMMENT_COUNT:
                    if ((uint64_t)value * 4 > parser->body_remaining) {
                        return set_error(
                            parser, FLAC_ERR_INDEX_OUT_OF_BOUNDS,
                            field_offset,
                            "Vorbis comment count %u needs at least %llu bytes, "
                            "%llu remain",
                            value,
                            (unsigned long long)((uint64_t)value * 4),
                            (unsigned long long)parser->body_remaining);
                    }
                    parser->comment_count = value;
                    parser->comment_index = 0;
                    if (value == 0) {
                        if (parser->body_remaining != 0) {
                            return set_error(
                                parser,
                                FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS,
                                parser->offset,
                                "Vorbis block has %llu trailing bytes after zero comments",
                                (unsigned long long)parser->body_remaining);
                        }
                        flac_status_t status = complete_block(parser);
                        if (status != FLAC_OK) {
                            return status;
                        }
                        break;
                    }
                    begin_u32(parser, false);
                    parser->body_state = BODY_VC_COMMENT_LENGTH;
                    break;

                case BODY_VC_COMMENT_LENGTH:
                    if ((uint64_t)value > parser->body_remaining) {
                        return set_error(
                            parser, FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS,
                            field_offset,
                            "Vorbis comment %u length %u exceeds %llu body bytes",
                            parser->comment_index, value,
                            (unsigned long long)parser->body_remaining);
                    }
                    string_buffer_reset(&parser->current_string);
                    parser->string_offset = parser->offset;
                    parser->string_remaining = value;
                    parser->body_state = BODY_VC_COMMENT_DATA;
                    break;

                case BODY_PIC_TYPE:
                    parser->picture.picture_type_offset = field_offset;
                    parser->picture.picture_type = value;
                    begin_u32(parser, true);
                    parser->body_state = BODY_PIC_MIME_LENGTH;
                    break;

                case BODY_PIC_MIME_LENGTH:
                    parser->picture.mime_length_offset = field_offset;
                    parser->picture.mime_length = value;
                    if ((uint64_t)value > parser->body_remaining) {
                        return set_error(
                            parser, FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS,
                            field_offset,
                            "picture MIME length %u exceeds %llu body bytes",
                            value,
                            (unsigned long long)parser->body_remaining);
                    }
                    string_buffer_reset(&parser->picture_mime);
                    parser->string_offset = parser->offset;
                    parser->picture.mime_offset = parser->offset;
                    parser->string_remaining = value;
                    parser->body_state = BODY_PIC_MIME_DATA;
                    break;

                case BODY_PIC_DESCRIPTION_LENGTH:
                    parser->picture.description_length_offset = field_offset;
                    parser->picture.description_length = value;
                    if ((uint64_t)value > parser->body_remaining) {
                        return set_error(
                            parser, FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS,
                            field_offset,
                            "picture description length %u exceeds %llu body bytes",
                            value,
                            (unsigned long long)parser->body_remaining);
                    }
                    string_buffer_reset(&parser->picture_description);
                    parser->string_offset = parser->offset;
                    parser->picture.description_offset = parser->offset;
                    parser->string_remaining = value;
                    parser->body_state = BODY_PIC_DESCRIPTION_DATA;
                    break;

                case BODY_PIC_WIDTH:
                    parser->picture.width_offset = field_offset;
                    parser->picture.width = value;
                    begin_u32(parser, true);
                    parser->body_state = BODY_PIC_HEIGHT;
                    break;

                case BODY_PIC_HEIGHT:
                    parser->picture.height_offset = field_offset;
                    parser->picture.height = value;
                    begin_u32(parser, true);
                    parser->body_state = BODY_PIC_COLOR_DEPTH;
                    break;

                case BODY_PIC_COLOR_DEPTH:
                    parser->picture.color_depth_offset = field_offset;
                    parser->picture.color_depth = value;
                    begin_u32(parser, true);
                    parser->body_state = BODY_PIC_COLORS_USED;
                    break;

                case BODY_PIC_COLORS_USED:
                    parser->picture.colors_used_offset = field_offset;
                    parser->picture.colors_used = value;
                    begin_u32(parser, true);
                    parser->body_state = BODY_PIC_IMAGE_LENGTH;
                    break;

                case BODY_PIC_IMAGE_LENGTH:
                    parser->picture.image_length_offset = field_offset;
                    parser->picture.image_length = value;
                    if ((uint64_t)value > parser->body_remaining) {
                        return set_error(
                            parser, FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS,
                            field_offset,
                            "picture image length %u exceeds %llu body bytes",
                            value,
                            (unsigned long long)parser->body_remaining);
                    }
                    parser->picture.image_data_offset = parser->offset;
                    parser->string_remaining = value;
                    parser->body_state = BODY_PIC_IMAGE_DATA;
                    break;

                default:
                    return set_error(parser, FLAC_ERR_INTERNAL, parser->offset,
                                      "unexpected u32 body state %d",
                                      (int)parser->body_state);
                }
                break;
            }

            case BODY_VC_VENDOR_DATA: {
                flac_status_t status = consume_payload_run(
                    parser, &position, end, &parser->string_remaining,
                    &parser->current_string);
                if (status != FLAC_OK) {
                    return status;
                }
                if (parser->string_remaining != 0) {
                    break;
                }
                status = emit_vorbis_vendor(parser, &parser->block);
                if (status != FLAC_OK) {
                    return status;
                }
                string_buffer_reset(&parser->current_string);
                begin_u32(parser, false);
                parser->body_state = BODY_VC_COMMENT_COUNT;
                break;
            }

            case BODY_VC_COMMENT_DATA: {
                flac_status_t status = consume_payload_run(
                    parser, &position, end, &parser->string_remaining,
                    &parser->current_string);
                if (status != FLAC_OK) {
                    return status;
                }
                if (parser->string_remaining != 0) {
                    break;
                }
                status = emit_vorbis_comment(parser, &parser->block);
                if (status != FLAC_OK) {
                    return status;
                }
                string_buffer_reset(&parser->current_string);
                ++parser->comment_index;

                if (parser->comment_index >= parser->comment_count) {
                    if (parser->body_remaining != 0) {
                        return set_error(
                            parser, FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS,
                            parser->offset,
                            "Vorbis block has %llu trailing bytes after %u comments",
                            (unsigned long long)parser->body_remaining,
                            parser->comment_count);
                    }
                    status = complete_block(parser);
                    if (status != FLAC_OK) {
                        return status;
                    }
                } else {
                    begin_u32(parser, false);
                    parser->body_state = BODY_VC_COMMENT_LENGTH;
                }
                break;
            }

            case BODY_PIC_MIME_DATA: {
                flac_status_t status = consume_payload_run(
                    parser, &position, end, &parser->string_remaining,
                    &parser->picture_mime);
                if (status != FLAC_OK) {
                    return status;
                }
                if (parser->string_remaining != 0) {
                    break;
                }
                begin_u32(parser, true);
                parser->body_state = BODY_PIC_DESCRIPTION_LENGTH;
                break;
            }

            case BODY_PIC_DESCRIPTION_DATA: {
                flac_status_t status = consume_payload_run(
                    parser, &position, end, &parser->string_remaining,
                    &parser->picture_description);
                if (status != FLAC_OK) {
                    return status;
                }
                if (parser->string_remaining != 0) {
                    break;
                }
                begin_u32(parser, true);
                parser->body_state = BODY_PIC_WIDTH;
                break;
            }

            case BODY_PIC_IMAGE_DATA: {
                flac_status_t status = consume_payload_run(
                    parser, &position, end, &parser->string_remaining, NULL);
                if (status != FLAC_OK) {
                    return status;
                }
                if (parser->string_remaining != 0) {
                    break;
                }
                status = emit_picture(parser, &parser->block);
                if (status != FLAC_OK) {
                    return status;
                }
                status = complete_block(parser);
                if (status != FLAC_OK) {
                    return status;
                }
                break;
            }
            }
            break;
        }

        case PHASE_DONE:
            return FLAC_OK;
        }
    }

    return FLAC_OK;
}

flac_status_t flac_parser_finish(flac_parser_t *parser) {
    if (parser == NULL) {
        return FLAC_ERR_INVALID_ARGUMENT;
    }
    if (parser->error.code != FLAC_OK) {
        return parser->error.code;
    }

    switch (parser->phase) {
    case PHASE_DONE:
        return FLAC_OK;

    case PHASE_MAGIC:
        return set_error(parser, FLAC_ERR_TRUNCATED_STREAM, parser->offset,
                         "truncated FLAC magic at end of input");

    case PHASE_HEADER:
        if (parser->header_have == 0 && parser->saw_last_block) {
            return FLAC_OK;
        }
        if (parser->header_have > 0) {
            return set_error(parser, FLAC_ERR_TRUNCATED_STREAM, parser->offset,
                             "truncated block header at offset %llu",
                             (unsigned long long)parser->offset);
        }
        if (!parser->saw_block) {
            return set_error(parser, FLAC_ERR_MISSING_LAST_BLOCK,
                             parser->offset,
                             "FLAC magic is present but no metadata block was found");
        }
        return set_error(parser, FLAC_ERR_MISSING_LAST_BLOCK, parser->offset,
                         "metadata stream ended before the last-block marker");

    case PHASE_BODY:
        return set_error(
            parser, FLAC_ERR_BLOCK_LENGTH_OUT_OF_BOUNDS, parser->offset,
            "block type %u declared %u body bytes; %llu remain unconsumed at EOF",
            parser->block.type, parser->block.declared_length,
            (unsigned long long)parser->body_remaining);
    }

    return set_error(parser, FLAC_ERR_INTERNAL, parser->offset,
                     "parser reached an invalid phase at finish");
}

void flac_parser_destroy(flac_parser_t *parser) {
    if (parser == NULL) {
        return;
    }
    string_buffer_free(&parser->current_string);
    string_buffer_free(&parser->picture_mime);
    string_buffer_free(&parser->picture_description);
    free(parser);
}
