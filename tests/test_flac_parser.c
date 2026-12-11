#include "flacmeta/flacmeta.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_count = 0;
static int failure_count = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        ++check_count;                                                         \
        if (!(condition)) {                                                    \
            ++failure_count;                                                   \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);       \
        }                                                                      \
    } while (0)

#define CHECK_STATUS(expression)                                               \
    do {                                                                       \
        flac_status_t check_status = (expression);                             \
        ++check_count;                                                         \
        if (check_status != FLAC_OK) {                                         \
            ++failure_count;                                                   \
            printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expression, \
                   flac_status_name(check_status));                           \
        }                                                                      \
    } while (0)

typedef struct byte_buffer {
    uint8_t *data;
    size_t length;
    size_t capacity;
} byte_buffer_t;

static void *xalloc(size_t size) {
    void *pointer = malloc(size);
    if (pointer == NULL) {
        perror("malloc");
        exit(1);
    }
    return pointer;
}

static void buffer_append(byte_buffer_t *buffer, const void *bytes,
                          size_t length) {
    if (buffer->length + length > buffer->capacity) {
        size_t capacity = buffer->capacity == 0 ? 4096 : buffer->capacity;
        while (capacity < buffer->length + length) {
            capacity *= 2;
        }
        buffer->data = realloc(buffer->data, capacity);
        if (buffer->data == NULL) {
            perror("realloc");
            exit(1);
        }
        buffer->capacity = capacity;
    }
    memcpy(buffer->data + buffer->length, bytes, length);
    buffer->length += length;
}

static void buffer_append_zero(byte_buffer_t *buffer, size_t length) {
    if (buffer->length + length > buffer->capacity) {
        size_t capacity = buffer->capacity == 0 ? 4096 : buffer->capacity;
        while (capacity < buffer->length + length) {
            capacity *= 2;
        }
        buffer->data = realloc(buffer->data, capacity);
        if (buffer->data == NULL) {
            perror("realloc");
            exit(1);
        }
        buffer->capacity = capacity;
    }
    memset(buffer->data + buffer->length, 0, length);
    buffer->length += length;
}

static void put_u32_be(byte_buffer_t *buffer, uint32_t value) {
    uint8_t bytes[4] = {(uint8_t)(value >> 24), (uint8_t)(value >> 16),
                        (uint8_t)(value >> 8), (uint8_t)value};
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void put_u32_le(byte_buffer_t *buffer, uint32_t value) {
    uint8_t bytes[4] = {(uint8_t)value, (uint8_t)(value >> 8),
                        (uint8_t)(value >> 16), (uint8_t)(value >> 24)};
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void put_block(byte_buffer_t *buffer, uint8_t type, bool last,
                      const uint8_t *body, size_t body_length) {
    uint8_t header[4] = {
        (uint8_t)((last ? 0x80 : 0x00) | (type & 0x7F)),
        (uint8_t)((body_length >> 16) & 0xFF),
        (uint8_t)((body_length >> 8) & 0xFF),
        (uint8_t)(body_length & 0xFF)};
    buffer_append(buffer, header, sizeof(header));
    if (body_length != 0) {
        buffer_append(buffer, body, body_length);
    }
}

static void make_streaminfo_body(uint8_t body[34]) {
    memset(body, 0, 34);
    body[0] = 0x10;
    body[1] = 0x00;
    body[2] = 0x10;
    body[3] = 0x00;
    body[4] = 0x00;
    body[5] = 0x12;
    body[6] = 0x34;
    body[7] = 0x00;
    body[8] = 0x56;
    body[9] = 0x78;

    uint64_t packed = ((uint64_t)44100 << 44) |
                      ((uint64_t)(2 - 1) << 41) |
                      ((uint64_t)(16 - 1) << 36) | 123456789ULL;
    for (int i = 0; i < 8; ++i) {
        body[10 + i] = (uint8_t)(packed >> (56 - i * 8));
    }
    for (int i = 0; i < 16; ++i) {
        body[18 + i] = (uint8_t)(0xA0 + i);
    }
}

typedef struct recorded_comment {
    uint32_t index;
    char text[256];
    size_t length;
    uint64_t offset;
} recorded_comment_t;

typedef struct recorded_picture {
    flac_picture_info_t info;
    char mime[128];
    char description[128];
} recorded_picture_t;

typedef struct recorder {
    flac_block_info_t blocks[16];
    int block_count;

    flac_streaminfo_t streaminfos[16];
    int streaminfo_count;

    char vendor[256];
    size_t vendor_length;
    uint64_t vendor_offset;

    recorded_comment_t comments[16];
    int comment_count;

    recorded_picture_t pictures[4];
    int picture_count;

    int complete_count;
    uint64_t complete_end;
} recorder_t;

static int record_block_header(void *user_data,
                               const flac_block_info_t *block) {
    recorder_t *recorder = (recorder_t *)user_data;
    if (recorder->block_count < 16) {
        recorder->blocks[recorder->block_count++] = *block;
    }
    return 0;
}

static int record_streaminfo(void *user_data,
                            const flac_block_info_t *block,
                            const flac_streaminfo_t *info) {
    (void)block;
    recorder_t *recorder = (recorder_t *)user_data;
    if (recorder->streaminfo_count < 16) {
        recorder->streaminfos[recorder->streaminfo_count++] = *info;
    }
    return 0;
}

static int record_vendor(void *user_data, const flac_block_info_t *block,
                        const uint8_t *text, size_t length, uint64_t offset) {
    (void)block;
    recorder_t *recorder = (recorder_t *)user_data;
    CHECK(length < sizeof(recorder->vendor));
    memcpy(recorder->vendor, text, length);
    recorder->vendor[length] = '\0';
    recorder->vendor_length = length;
    recorder->vendor_offset = offset;
    return 0;
}

static int record_comment(void *user_data, const flac_block_info_t *block,
                          uint32_t index, const uint8_t *text, size_t length,
                          uint64_t offset) {
    (void)block;
    recorder_t *recorder = (recorder_t *)user_data;
    if (recorder->comment_count < 16) {
        recorded_comment_t *comment = &recorder->comments[recorder->comment_count++];
        comment->index = index;
        comment->length = length;
        comment->offset = offset;
        CHECK(length < sizeof(comment->text));
        memcpy(comment->text, text, length);
        comment->text[length] = '\0';
    }
    return 0;
}

static int record_picture(void *user_data, const flac_block_info_t *block,
                         const flac_picture_info_t *picture) {
    (void)block;
    recorder_t *recorder = (recorder_t *)user_data;
    if (recorder->picture_count >= 4) {
        return 1;
    }
    recorded_picture_t *recorded = &recorder->pictures[recorder->picture_count++];
    recorded->info = *picture;
    CHECK(picture->mime_length < sizeof(recorded->mime));
    if (picture->mime_length != 0) {
        memcpy(recorded->mime, picture->mime, picture->mime_length);
    }
    recorded->mime[picture->mime_length] = '\0';
    recorded->info.mime = (const uint8_t *)recorded->mime;
    recorded->info.mime_length = picture->mime_length;

    CHECK(picture->description_length < sizeof(recorded->description));
    if (picture->description_length != 0) {
        memcpy(recorded->description, picture->description,
               picture->description_length);
    }
    recorded->description[picture->description_length] = '\0';
    recorded->info.description = (const uint8_t *)recorded->description;
    recorded->info.description_length = picture->description_length;
    return 0;
}

static int record_complete(void *user_data, uint64_t end_offset) {
    recorder_t *recorder = (recorder_t *)user_data;
    ++recorder->complete_count;
    recorder->complete_end = end_offset;
    return 0;
}

static void install_recorder(flac_sink_t *sink, recorder_t *recorder) {
    memset(sink, 0, sizeof(*sink));
    memset(recorder, 0, sizeof(*recorder));
    sink->user_data = recorder;
    sink->on_block_header = record_block_header;
    sink->on_streaminfo = record_streaminfo;
    sink->on_vorbis_vendor = record_vendor;
    sink->on_vorbis_comment = record_comment;
    sink->on_picture = record_picture;
    sink->on_complete = record_complete;
}

static flac_status_t parse_whole(const uint8_t *data, size_t length,
                                 recorder_t *recorder) {
    flac_sink_t sink;
    if (recorder != NULL) {
        install_recorder(&sink, recorder);
    } else {
        memset(&sink, 0, sizeof(sink));
    }

    flac_parser_t *parser = flac_parser_create(NULL, &sink);
    if (parser == NULL) {
        return FLAC_ERR_NOMEM;
    }
    flac_status_t status = flac_parser_feed(parser, data, length);
    if (status == FLAC_OK) {
        status = flac_parser_finish(parser);
    }
    flac_parser_destroy(parser);
    return status;
}

static flac_status_t parse_chunks(const uint8_t *data, size_t length,
                                  recorder_t *recorder,
                                  const size_t *chunk_sizes,
                                  size_t chunk_count) {
    flac_sink_t sink;
    install_recorder(&sink, recorder);
    flac_parser_t *parser = flac_parser_create(NULL, &sink);
    if (parser == NULL) {
        return FLAC_ERR_NOMEM;
    }

    size_t position = 0;
    size_t size_index = 0;
    while (position < length) {
        size_t chunk_size = chunk_sizes[size_index % chunk_count];
        ++size_index;
        if (chunk_size > length - position) {
            chunk_size = length - position;
        }
        flac_status_t status =
            flac_parser_feed(parser, data + position, chunk_size);
        if (status != FLAC_OK) {
            flac_parser_destroy(parser);
            return status;
        }
        position += chunk_size;
    }
    flac_status_t status = flac_parser_finish(parser);
    flac_parser_destroy(parser);
    return status;
}

static flac_status_t parse_random_chunks(const uint8_t *data, size_t length,
                                         recorder_t *recorder,
                                         unsigned seed, int max_chunk) {
    flac_sink_t sink;
    install_recorder(&sink, recorder);
    flac_parser_t *parser = flac_parser_create(NULL, &sink);
    if (parser == NULL) {
        return FLAC_ERR_NOMEM;
    }

    srand(seed);
    size_t position = 0;
    while (position < length) {
        size_t chunk_size = (size_t)(1 + rand() % max_chunk);
        if (chunk_size > length - position) {
            chunk_size = length - position;
        }
        flac_status_t status =
            flac_parser_feed(parser, data + position, chunk_size);
        if (status != FLAC_OK) {
            flac_parser_destroy(parser);
            return status;
        }
        position += chunk_size;
    }
    flac_status_t status = flac_parser_finish(parser);
    flac_parser_destroy(parser);
    return status;
}

static void build_rich_fixture(byte_buffer_t *fixture) {
    static const uint8_t magic[4] = {'f', 'L', 'a', 'C'};
    uint8_t streaminfo[34];
    uint8_t unknown_body[37];
    uint8_t image_data[32];
    const uint8_t mime[] = "image/png";
    const uint8_t description[] = "\xe5\xb0\x81\xe9\x9d\xa2\xe5\x9b\xbe";
    const char *vendor = "FlacMeta Test";
    const char *comments[] = {"TITLE=\xe6\xb5\x8b\xe8\xaf\x95",
                              "ARTIST=Codex", "EMPTY=",
                              "DESC=multi\nline"};

    make_streaminfo_body(streaminfo);
    for (size_t i = 0; i < sizeof(unknown_body); ++i) {
        unknown_body[i] = (uint8_t)i;
    }
    for (size_t i = 0; i < sizeof(image_data); ++i) {
        image_data[i] = (uint8_t)(0x40 + i);
    }

    buffer_append(fixture, magic, sizeof(magic));
    put_block(fixture, 0, false, streaminfo, sizeof(streaminfo));
    put_block(fixture, 100, false, unknown_body, sizeof(unknown_body));

    uint8_t padding[128];
    memset(padding, 0, sizeof(padding));
    put_block(fixture, 1, false, padding, sizeof(padding));

    byte_buffer_t vorbis = {0};
    put_u32_le(&vorbis, strlen(vendor));
    buffer_append(&vorbis, vendor, strlen(vendor));
    put_u32_le(&vorbis, 4);
    for (size_t i = 0; i < 4; ++i) {
        size_t length = strlen(comments[i]);
        put_u32_le(&vorbis, (uint32_t)length);
        buffer_append(&vorbis, comments[i], length);
    }
    put_block(fixture, 4, false, vorbis.data, vorbis.length);
    free(vorbis.data);

    byte_buffer_t picture = {0};
    put_u32_be(&picture, 3);
    put_u32_be(&picture, sizeof(mime) - 1);
    buffer_append(&picture, mime, sizeof(mime) - 1);
    put_u32_be(&picture, sizeof(description) - 1);
    buffer_append(&picture, description, sizeof(description) - 1);
    put_u32_be(&picture, 64);
    put_u32_be(&picture, 48);
    put_u32_be(&picture, 24);
    put_u32_be(&picture, 0);
    put_u32_be(&picture, sizeof(image_data));
    buffer_append(&picture, image_data, sizeof(image_data));
    put_block(fixture, 6, true, picture.data, picture.length);
    free(picture.data);
}

static void assert_rich_recorder(const recorder_t *recorder) {
    CHECK(recorder->block_count == 5);
    CHECK(recorder->complete_count == 1);
    CHECK(recorder->complete_end == 387);

    const flac_block_info_t expected_blocks[5] = {
        {0, false, 34, 4, 8, 42},
        {100, false, 37, 42, 46, 83},
        {1, false, 128, 83, 87, 215},
        {4, false, 82, 215, 219, 301},
        {6, true, 82, 301, 305, 387}};
    for (int i = 0; i < 5 && i < recorder->block_count; ++i) {
        CHECK(recorder->blocks[i].type == expected_blocks[i].type);
        CHECK(recorder->blocks[i].last == expected_blocks[i].last);
        CHECK(recorder->blocks[i].declared_length ==
              expected_blocks[i].declared_length);
        CHECK(recorder->blocks[i].header_offset ==
              expected_blocks[i].header_offset);
        CHECK(recorder->blocks[i].body_offset ==
              expected_blocks[i].body_offset);
        CHECK(recorder->blocks[i].end_offset == expected_blocks[i].end_offset);
    }

    CHECK(recorder->streaminfo_count == 1);
    const flac_streaminfo_t *info = &recorder->streaminfos[0];
    CHECK(info->min_block_size == 4096);
    CHECK(info->max_block_size == 4096);
    CHECK(info->min_frame_size == 0x001234);
    CHECK(info->max_frame_size == 0x005678);
    CHECK(info->sample_rate == 44100);
    CHECK(info->channels == 2);
    CHECK(info->bits_per_sample == 16);
    CHECK(info->total_samples == 123456789ULL);
    CHECK(info->md5[0] == 0xA0);
    CHECK(info->md5[15] == 0xAF);

    CHECK(recorder->vendor_length == 13);
    CHECK(recorder->vendor_offset == 223);
    CHECK(strcmp(recorder->vendor, "FlacMeta Test") == 0);

    CHECK(recorder->comment_count == 4);
    static const uint64_t comment_offsets[4] = {244, 260, 276, 286};
    static const char *comment_values[4] = {
        "TITLE=\xe6\xb5\x8b\xe8\xaf\x95", "ARTIST=Codex", "EMPTY=",
        "DESC=multi\nline"};
    for (int i = 0; i < 4 && i < recorder->comment_count; ++i) {
        CHECK(recorder->comments[i].index == (uint32_t)i);
        CHECK(recorder->comments[i].offset == comment_offsets[i]);
        CHECK(strcmp(recorder->comments[i].text, comment_values[i]) == 0);
        CHECK(recorder->comments[i].length == strlen(comment_values[i]));
    }

    CHECK(recorder->picture_count == 1);
    const flac_picture_info_t *picture = &recorder->pictures[0].info;
    CHECK(picture->picture_type == 3);
    CHECK(picture->mime_length == 9);
    CHECK(picture->mime_offset == 313);
    CHECK(strcmp((const char *)picture->mime, "image/png") == 0);
    CHECK(picture->description_length == 9);
    CHECK(picture->description_offset == 326);
    CHECK(strcmp((const char *)picture->description,
                 "\xe5\xb0\x81\xe9\x9d\xa2\xe5\x9b\xbe") == 0);
    CHECK(picture->width == 64);
    CHECK(picture->height == 48);
    CHECK(picture->color_depth == 24);
    CHECK(picture->colors_used == 0);
    CHECK(picture->image_length == 32);
    CHECK(picture->picture_type_offset == 305);
    CHECK(picture->mime_length_offset == 309);
    CHECK(picture->description_length_offset == 322);
    CHECK(picture->width_offset == 335);
    CHECK(picture->height_offset == 339);
    CHECK(picture->color_depth_offset == 343);
    CHECK(picture->colors_used_offset == 347);
    CHECK(picture->image_length_offset == 351);
    CHECK(picture->image_data_offset == 355);
}

static void expect_error_code(const uint8_t *data, size_t length,
                              flac_status_t expected, uint64_t expected_offset) {
    flac_parser_t *parser = flac_parser_create(NULL, NULL);
    CHECK(parser != NULL);
    flac_status_t status = flac_parser_feed(parser, data, length);
    if (status == FLAC_OK) {
        status = flac_parser_finish(parser);
    }
    const flac_error_t *error = flac_parser_error(parser);
    CHECK(status == expected);
    CHECK(error->code == expected);
    CHECK(error->offset == expected_offset);
    flac_parser_destroy(parser);
}

static void test_rich_and_fragmentation(const uint8_t *rich, size_t rich_length) {
    recorder_t recorder;
    CHECK_STATUS(parse_whole(rich, rich_length, &recorder));
    assert_rich_recorder(&recorder);

    const size_t fixed_sizes[] = {1, 2, 3, 5, 7, 13, 64, 257, 4096};
    for (size_t i = 0; i < sizeof(fixed_sizes) / sizeof(fixed_sizes[0]); ++i) {
        recorder_t fragmented;
        CHECK_STATUS(parse_chunks(rich, rich_length, &fragmented,
                                  &fixed_sizes[i], 1));
        assert_rich_recorder(&fragmented);
    }

    const size_t cycling_sizes[] = {1, 3, 7, 16, 64, 257};
    for (unsigned seed = 1; seed <= 40; ++seed) {
        recorder_t fragmented;
        CHECK_STATUS(parse_random_chunks(rich, rich_length, &fragmented,
                                         seed, 257));
        assert_rich_recorder(&fragmented);
        (void)cycling_sizes;
    }

    recorder_t cycling;
    CHECK_STATUS(parse_chunks(rich, rich_length, &cycling, cycling_sizes,
                              sizeof(cycling_sizes) / sizeof(cycling_sizes[0])));
    assert_rich_recorder(&cycling);
}

static void test_error_cases(void) {
    static const uint8_t bad_magic[8] = {'X', 'L', 'a', 'C', 0, 0, 0, 0};
    expect_error_code(bad_magic, sizeof(bad_magic), FLAC_ERR_INVALID_MAGIC, 0);

    static const uint8_t truncated_magic[3] = {'f', 'L', 'a'};
    expect_error_code(truncated_magic, sizeof(truncated_magic),
                      FLAC_ERR_TRUNCATED_STREAM, 3);

    static const uint8_t truncated_header[6] = {'f', 'L', 'a', 'C', 0x00, 0x00};
    expect_error_code(truncated_header, sizeof(truncated_header),
                      FLAC_ERR_TRUNCATED_STREAM, 6);

    byte_buffer_t truncated_block = {0};
    static const uint8_t magic[4] = {'f', 'L', 'a', 'C'};
    uint8_t streaminfo[34];
    make_streaminfo_body(streaminfo);
    buffer_append(&truncated_block, magic, sizeof(magic));
    uint8_t truncated_si_header[4] = {0x00, 0x00, 0x00, 34};
    buffer_append(&truncated_block, truncated_si_header,
                  sizeof(truncated_si_header));
    buffer_append(&truncated_block, streaminfo, 10);
    expect_error_code(truncated_block.data, truncated_block.length,
                      FLAC_ERR_BLOCK_LENGTH_OUT_OF_BOUNDS,
                      truncated_block.length);
    free(truncated_block.data);

    byte_buffer_t bad_si_length = {0};
    buffer_append(&bad_si_length, magic, sizeof(magic));
    uint8_t body[33] = {0};
    put_block(&bad_si_length, 0, false, body, sizeof(body));
    expect_error_code(bad_si_length.data, bad_si_length.length,
                      FLAC_ERR_INVALID_STREAMINFO_LENGTH, 5);
    free(bad_si_length.data);

    byte_buffer_t first_padding = {0};
    buffer_append(&first_padding, magic, sizeof(magic));
    put_block(&first_padding, 1, true, NULL, 0);
    expect_error_code(first_padding.data, first_padding.length,
                      FLAC_ERR_FIRST_BLOCK_NOT_STREAMINFO, 4);
    free(first_padding.data);

    byte_buffer_t duplicate_si = {0};
    buffer_append(&duplicate_si, magic, sizeof(magic));
    uint8_t si[34];
    make_streaminfo_body(si);
    put_block(&duplicate_si, 0, false, si, sizeof(si));
    put_block(&duplicate_si, 0, false, NULL, 0);
    expect_error_code(duplicate_si.data, duplicate_si.length,
                      FLAC_ERR_DUPLICATE_STREAMINFO, 42);
    free(duplicate_si.data);

    byte_buffer_t duplicate_last = {0};
    buffer_append(&duplicate_last, magic, sizeof(magic));
    put_block(&duplicate_last, 0, true, si, sizeof(si));
    put_block(&duplicate_last, 1, false, NULL, 0);
    expect_error_code(duplicate_last.data, duplicate_last.length,
                      FLAC_ERR_DUPLICATE_LAST_BLOCK, 42);
    free(duplicate_last.data);

    byte_buffer_t missing_last = {0};
    buffer_append(&missing_last, magic, sizeof(magic));
    put_block(&missing_last, 0, false, si, sizeof(si));
    expect_error_code(missing_last.data, missing_last.length,
                      FLAC_ERR_MISSING_LAST_BLOCK, 42);
    free(missing_last.data);

    byte_buffer_t vendor_overflow = {0};
    byte_buffer_t vendor_body = {0};
    put_u32_le(&vendor_body, 100);
    buffer_append(&vendor_body, "abc", 3);
    buffer_append(&vendor_overflow, magic, sizeof(magic));
    put_block(&vendor_overflow, 0, false, streaminfo, sizeof(streaminfo));
    put_block(&vendor_overflow, 4, false, vendor_body.data, vendor_body.length);
    expect_error_code(vendor_overflow.data, vendor_overflow.length,
                      FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS, 46);
    free(vendor_body.data);
    free(vendor_overflow.data);

    byte_buffer_t count_overflow = {0};
    byte_buffer_t count_body = {0};
    put_u32_le(&count_body, 0);
    put_u32_le(&count_body, 1000000);
    buffer_append(&count_overflow, magic, sizeof(magic));
    put_block(&count_overflow, 0, false, streaminfo, sizeof(streaminfo));
    put_block(&count_overflow, 4, false, count_body.data, count_body.length);
    expect_error_code(count_overflow.data, count_overflow.length,
                      FLAC_ERR_INDEX_OUT_OF_BOUNDS, 50);
    free(count_body.data);
    free(count_overflow.data);

    byte_buffer_t comment_overflow = {0};
    byte_buffer_t comment_body = {0};
    put_u32_le(&comment_body, 0);
    put_u32_le(&comment_body, 1);
    put_u32_le(&comment_body, 100);
    buffer_append(&comment_overflow, magic, sizeof(magic));
    put_block(&comment_overflow, 0, false, streaminfo, sizeof(streaminfo));
    put_block(&comment_overflow, 4, false, comment_body.data,
              comment_body.length);
    expect_error_code(comment_overflow.data, comment_overflow.length,
                      FLAC_ERR_VORBIS_LENGTH_OUT_OF_BOUNDS, 54);
    free(comment_body.data);
    free(comment_overflow.data);

    byte_buffer_t picture_overflow = {0};
    byte_buffer_t picture_body = {0};
    put_u32_be(&picture_body, 1);
    put_u32_be(&picture_body, 0);
    put_u32_be(&picture_body, 0);
    put_u32_be(&picture_body, 1);
    put_u32_be(&picture_body, 2);
    put_u32_be(&picture_body, 3);
    put_u32_be(&picture_body, 0);
    put_u32_be(&picture_body, 100);
    buffer_append(&picture_overflow, magic, sizeof(magic));
    put_block(&picture_overflow, 0, false, streaminfo, sizeof(streaminfo));
    put_block(&picture_overflow, 6, false, picture_body.data,
              picture_body.length);
    flac_parser_t *parser = flac_parser_create(NULL, NULL);
    CHECK(flac_parser_feed(parser, picture_overflow.data,
                           picture_overflow.length) != FLAC_OK);
    CHECK(flac_parser_error(parser)->code ==
          FLAC_ERR_PICTURE_LENGTH_OUT_OF_BOUNDS);
    flac_parser_destroy(parser);
    free(picture_body.data);
    free(picture_overflow.data);
}

static void test_unknown_boundary_and_state(void) {
    byte_buffer_t fixture = {0};
    static const uint8_t magic[4] = {'f', 'L', 'a', 'C'};
    uint8_t streaminfo[34];
    uint8_t disguised[20];
    memset(disguised, 0xAB, sizeof(disguised));
    memcpy(disguised, "fLaC", 4);
    disguised[4] = 0x84;
    disguised[5] = 0x00;
    disguised[6] = 0x12;
    disguised[7] = 0x34;

    make_streaminfo_body(streaminfo);
    buffer_append(&fixture, magic, sizeof(magic));
    put_block(&fixture, 0, false, streaminfo, sizeof(streaminfo));
    put_block(&fixture, 100, false, disguised, sizeof(disguised));
    put_block(&fixture, 1, true, NULL, 0);

    recorder_t recorder;
    CHECK_STATUS(parse_random_chunks(fixture.data, fixture.length, &recorder,
                                     77, 37));
    CHECK(recorder.block_count == 3);
    CHECK(recorder.blocks[1].type == 100);
    CHECK(recorder.blocks[1].end_offset ==
           recorder.blocks[2].header_offset);
    CHECK(recorder.blocks[2].type == 1);
    CHECK(recorder.blocks[2].last);
    CHECK(recorder.complete_end == fixture.length);
    free(fixture.data);

    byte_buffer_t large = {0};
    buffer_append(&large, magic, sizeof(magic));
    put_block(&large, 0, false, streaminfo, sizeof(streaminfo));
    for (int i = 0; i < 2; ++i) {
        uint8_t header[4] = {(uint8_t)(i == 1 ? 0x81 : 0x01), 0x10, 0x00,
                              0x00};
        buffer_append(&large, header, sizeof(header));
        buffer_append_zero(&large, 1u << 20);
    }
    recorder_t large_recorder;
    CHECK_STATUS(parse_chunks(large.data, large.length, &large_recorder,
                               &(size_t){4096}, 1));
    CHECK(large_recorder.block_count == 3);
    CHECK(large_recorder.complete_end == large.length);
    CHECK(flac_parser_state_bytes() < FLACMETA_STATE_LIMIT_BYTES);
    free(large.data);
}

static void test_truncation_stability(const uint8_t *rich, size_t length) {
    const size_t cuts[] = {1, 4, 5, 8, 42, 43, 83, 215, 301, 305, 351, 355,
                           386};
    for (size_t i = 0; i < sizeof(cuts) / sizeof(cuts[0]); ++i) {
        size_t cut = cuts[i];
        if (cut > length) {
            continue;
        }
        flac_status_t whole_status = parse_whole(rich, cut, NULL);

        flac_parser_t *parser = flac_parser_create(NULL, NULL);
        CHECK(parser != NULL);
        flac_status_t byte_status = FLAC_OK;
        for (size_t offset = 0; offset < cut; ++offset) {
            byte_status = flac_parser_feed(parser, rich + offset, 1);
            if (byte_status != FLAC_OK) {
                break;
            }
        }
        if (byte_status == FLAC_OK) {
            byte_status = flac_parser_finish(parser);
        }
        CHECK(whole_status != FLAC_OK);
        CHECK(byte_status == whole_status);
        flac_parser_destroy(parser);
    }
}

static void test_mutation_fuzzing(const uint8_t *rich, size_t length) {
    uint8_t *mutated = xalloc(length);
    for (unsigned seed = 1; seed <= 1000; ++seed) {
        memcpy(mutated, rich, length);
        srand(seed);
        if ((seed & 1U) != 0) {
            size_t cut = 1 + (size_t)(rand() % (int)length);
            flac_status_t status = parse_whole(mutated, cut, NULL);
            CHECK(status >= FLAC_OK && status <= FLAC_ERR_INTERNAL);
        } else {
            size_t position = (size_t)(rand() % (int)length);
            mutated[position] = (uint8_t)(rand() & 0xFF);
            flac_status_t status = parse_whole(mutated, length, NULL);
            CHECK(status >= FLAC_OK && status <= FLAC_ERR_INTERNAL);
        }
    }
    free(mutated);
}

int main(void) {
    byte_buffer_t rich = {0};
    build_rich_fixture(&rich);
    CHECK(rich.length == 387);

    test_rich_and_fragmentation(rich.data, rich.length);
    test_error_cases();
    test_unknown_boundary_and_state();
    test_truncation_stability(rich.data, rich.length);
    test_mutation_fuzzing(rich.data, rich.length);

    free(rich.data);
    printf("flacmeta tests: %d checks, %d failures\n", check_count,
           failure_count);
    return failure_count == 0 ? 0 : 1;
}
