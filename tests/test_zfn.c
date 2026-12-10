#include "zfn/zfn.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks;
static int g_failures;

#define CHECK(condition) do { \
    ++g_checks; \
    if (!(condition)) { \
        ++g_failures; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
    } \
} while (0)

typedef struct blob {
    uint8_t *data;
    size_t length;
    size_t capacity;
} Blob;

static void blob_reserve(Blob *blob, size_t extra) {
    if (blob->length + extra <= blob->capacity) return;
    size_t capacity = blob->capacity == 0 ? 1024 : blob->capacity;
    while (capacity < blob->length + extra) capacity *= 2;
    uint8_t *data = (uint8_t *)realloc(blob->data, capacity);
    if (data == NULL) {
        fprintf(stderr, "out of memory in test fixture\n");
        exit(2);
    }
    blob->data = data;
    blob->capacity = capacity;
}

static void blob_put(Blob *blob, const void *data, size_t length) {
    blob_reserve(blob, length);
    memcpy(blob->data + blob->length, data, length);
    blob->length += length;
}

static void blob_u8(Blob *blob, uint8_t value) {
    blob_put(blob, &value, 1);
}

static void blob_le24(Blob *blob, uint32_t value) {
    uint8_t bytes[3] = {(uint8_t)value, (uint8_t)(value >> 8),
                         (uint8_t)(value >> 16)};
    blob_put(blob, bytes, sizeof(bytes));
}

static void blob_le32(Blob *blob, uint32_t value) {
    uint8_t bytes[4] = {(uint8_t)value, (uint8_t)(value >> 8),
                        (uint8_t)(value >> 16), (uint8_t)(value >> 24)};
    blob_put(blob, bytes, sizeof(bytes));
}

static void blob_le64(Blob *blob, uint64_t value, size_t length) {
    uint8_t bytes[8] = {0};
    for (size_t i = 0; i < length; ++i) {
        bytes[i] = (uint8_t)(value >> (8u * i));
    }
    blob_put(blob, bytes, length);
}

static void blob_magic_zstd(Blob *blob) {
    static const uint8_t magic[4] = {0x28, 0xB5, 0x2F, 0xFD};
    blob_put(blob, magic, sizeof(magic));
}

static void blob_magic_skippable(Blob *blob, uint8_t low_nibble) {
    uint8_t magic[4] = {(uint8_t)(0x50 | (low_nibble & 0x0F)), 0x2A, 0x4D, 0x18};
    blob_put(blob, magic, sizeof(magic));
}

static void blob_free(Blob *blob) {
    free(blob->data);
    memset(blob, 0, sizeof(*blob));
}

typedef struct block_spec {
    uint8_t type;
    uint32_t size;
    const uint8_t *payload;
    size_t payload_length;
    uint8_t rle_byte;
} BlockSpec;

typedef struct frame_spec {
    uint8_t descriptor;
    int write_window;
    uint8_t window;
    int write_dictionary;
    size_t dictionary_size;
    uint32_t dictionary_id;
    int write_content_size;
    size_t content_size_bytes;
    uint64_t content_size_wire;
    int write_checksum;
    uint32_t checksum;
    const BlockSpec *blocks;
    size_t block_count;
} FrameSpec;

static void build_frame(Blob *blob, const FrameSpec *spec) {
    blob_magic_zstd(blob);
    blob_u8(blob, spec->descriptor);
    if (spec->write_window) blob_u8(blob, spec->window);
    if (spec->write_dictionary) {
        blob_le64(blob, spec->dictionary_id, spec->dictionary_size);
    }
    if (spec->write_content_size) {
        blob_le64(blob, spec->content_size_wire, spec->content_size_bytes);
    }
    for (size_t i = 0; i < spec->block_count; ++i) {
        const BlockSpec *block = &spec->blocks[i];
        int last = (i + 1 == spec->block_count);
        uint32_t header = (uint32_t)(last ? 1 : 0) |
                          ((uint32_t)block->type << 1) |
                          (block->size << 3);
        blob_le24(blob, header);
        if (block->type == 1) {
            blob_u8(blob, block->rle_byte);
        } else if (block->payload_length != 0) {
            blob_put(blob, block->payload, block->payload_length);
        } else if (block->type == 0 || block->type == 2) {
            uint8_t generated[256];
            size_t count = block->size < sizeof(generated)
                ? block->size : sizeof(generated);
            for (size_t j = 0; j < count; ++j) {
                generated[j] = (uint8_t)((j * 17 + block->type * 31) & 0xFF);
            }
            blob_put(blob, generated, count);
        }
    }
    if (spec->write_checksum) blob_le32(blob, spec->checksum);
}

typedef struct recorded_event {
    uint64_t sequence;
    zfn_record_kind kind;
    zfn_frame_info frame;
    zfn_bad_packet_info bad;
} RecordedEvent;

typedef struct recorder {
    RecordedEvent *events;
    size_t count;
    size_t capacity;
} Recorder;

static void recorder_callback(void *user_data, const zfn_event *event) {
    Recorder *recorder = (Recorder *)user_data;
    if (recorder->count == recorder->capacity) {
        size_t capacity = recorder->capacity == 0 ? 16 : recorder->capacity * 2;
        RecordedEvent *events = (RecordedEvent *)realloc(
            recorder->events, capacity * sizeof(*events));
        if (events == NULL) {
            fprintf(stderr, "out of memory in recorder\n");
            exit(2);
        }
        recorder->events = events;
        recorder->capacity = capacity;
    }
    RecordedEvent *out = &recorder->events[recorder->count++];
    memset(out, 0, sizeof(*out));
    out->sequence = event->sequence;
    out->kind = event->kind;
    if (event->kind == ZFN_RECORD_FRAME) {
        out->frame = event->record.frame;
    } else {
        out->bad = event->record.bad_packet;
    }
}

typedef struct run_result {
    Recorder recorder;
    zfn_status finish_status;
    zfn_stats stats;
} RunResult;

static RunResult run_bytes(const uint8_t *data, size_t length, size_t chunk_size) {
    RunResult result;
    memset(&result, 0, sizeof(result));
    zfn_options options;
    zfn_options_default(&options);
    options.on_event = recorder_callback;
    options.user_data = &result.recorder;
    zfn_navigator *navigator = zfn_create(&options);
    if (navigator == NULL) {
        fprintf(stderr, "zfn_create failed\n");
        exit(2);
    }

    size_t offset = 0;
    while (offset < length) {
        size_t take = chunk_size == 0 ? length - offset
                                      : chunk_size;
        if (take > length - offset) take = length - offset;
        zfn_status status = zfn_feed(navigator, data + offset, take);
        if (status != ZFN_OK) {
            printf("unexpected feed status %d at %zu\n", (int)status, offset);
            exit(2);
        }
        offset += take;
    }
    result.finish_status = zfn_finish(navigator);
    zfn_stats_get(navigator, &result.stats);
    zfn_destroy(navigator);
    return result;
}

static void run_free(RunResult *result) {
    free(result->recorder.events);
    memset(result, 0, sizeof(*result));
}

typedef struct string_buffer {
    char *data;
    size_t length;
    size_t capacity;
} StringBuffer;

static void string_appendf(StringBuffer *string, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int needed = vsnprintf(NULL, 0, format, args);
    va_end(args);
    if (needed < 0) return;
    if (string->length + (size_t)needed + 1 > string->capacity) {
        size_t capacity = string->capacity == 0 ? 256 : string->capacity;
        while (capacity < string->length + (size_t)needed + 1) capacity *= 2;
        char *data = (char *)realloc(string->data, capacity);
        if (data == NULL) {
            fprintf(stderr, "out of memory in canonical string\n");
            exit(2);
        }
        string->data = data;
        string->capacity = capacity;
    }
    va_start(args, format);
    vsnprintf(string->data + string->length, (size_t)needed + 1, format, args);
    va_end(args);
    string->length += (size_t)needed;
}

static char *canonical_records(const Recorder *recorder) {
    StringBuffer string = {0};
    for (size_t i = 0; i < recorder->count; ++i) {
        const RecordedEvent *event = &recorder->events[i];
        if (event->kind == ZFN_RECORD_FRAME) {
            const zfn_frame_info *f = &event->frame;
            string_appendf(&string,
                "F seq=%llu idx=%llu start=%llu end=%llu kind=%d flags=%u "
                "desc=%02x didflag=%u fcsflag=%u csflag=%u single=%u wlog=%u "
                "win=%llu fcs=%llu hasfcs=%d did=%u hasdid=%d csum=%08x "
                "hascs=%d blocks=%llu raw=%llu rle=%llu comp=%llu payload=%llu "
                "skip=%llu fp=%016llx dup=%llu\n",
                (unsigned long long)event->sequence,
                (unsigned long long)f->index,
                (unsigned long long)f->start_offset,
                (unsigned long long)f->end_offset,
                (int)f->kind, f->flags, f->frame_header_descriptor,
                f->dictionary_id_flag, f->content_size_flag,
                f->content_checksum_flag, f->single_segment_flag, f->window_log,
                (unsigned long long)f->window_size,
                (unsigned long long)f->content_size,
                (f->flags & ZFN_FRAME_FLAG_HAS_CONTENT_SIZE) != 0,
                f->dictionary_id,
                (f->flags & ZFN_FRAME_FLAG_HAS_DICTIONARY_ID) != 0,
                f->content_checksum,
                (f->flags & ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM) != 0,
                (unsigned long long)f->block_count,
                (unsigned long long)f->raw_block_count,
                (unsigned long long)f->rle_block_count,
                (unsigned long long)f->compressed_block_count,
                (unsigned long long)f->encoded_block_payload_bytes,
                (unsigned long long)f->skippable_payload_size,
                (unsigned long long)f->fingerprint,
                (unsigned long long)f->duplicate_of_index);
        } else {
            const zfn_bad_packet_info *b = &event->bad;
            string_appendf(&string,
                "B seq=%llu idx=%llu start=%llu end=%llu errOff=%llu "
                "cand=%llu next=%llu code=%d reason=%s\n",
                (unsigned long long)event->sequence,
                (unsigned long long)b->index,
                (unsigned long long)b->start_offset,
                (unsigned long long)b->end_offset,
                (unsigned long long)b->error_offset,
                (unsigned long long)b->rejected_candidates,
                (unsigned long long)b->next_frame_index,
                (int)b->code, b->reason);
        }
    }
    if (string.data == NULL) {
        string.data = (char *)calloc(1, 1);
    }
    return string.data;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void check_chunk_invariance(const Blob *blob, const char *label) {
    RunResult whole = run_bytes(blob->data, blob->length, 0);
    char *base = canonical_records(&whole.recorder);
    static const size_t chunk_sizes[] = {
        1, 2, 3, 5, 7, 13, 16, 31, 64, 127, 257, 1024, 4096
    };

    for (size_t i = 0; i < sizeof(chunk_sizes) / sizeof(chunk_sizes[0]); ++i) {
        RunResult chunked = run_bytes(blob->data, blob->length, chunk_sizes[i]);
        char *actual = canonical_records(&chunked.recorder);
        CHECK(strcmp(base, actual) == 0);
        CHECK(chunked.finish_status == whole.finish_status);
        if (strcmp(base, actual) != 0) {
            printf("chunk mismatch for %s at chunk %zu\n--- whole ---\n%s--- chunk ---\n%s",
                   label, chunk_sizes[i], base, actual);
        }
        free(actual);
        run_free(&chunked);
    }

    uint32_t random_state = 0x12345678u;
    for (int round = 0; round < 40; ++round) {
        size_t chunk_size = 1 + (xorshift32(&random_state) % 97);
        RunResult chunked = run_bytes(blob->data, blob->length, chunk_size);
        char *actual = canonical_records(&chunked.recorder);
        CHECK(strcmp(base, actual) == 0);
        CHECK(chunked.finish_status == whole.finish_status);
        free(actual);
        run_free(&chunked);
    }

    free(base);
    run_free(&whole);
}

static const RecordedEvent *nth_frame(const Recorder *recorder, size_t index) {
    size_t seen = 0;
    for (size_t i = 0; i < recorder->count; ++i) {
        if (recorder->events[i].kind == ZFN_RECORD_FRAME) {
            if (seen == index) return &recorder->events[i];
            ++seen;
        }
    }
    return NULL;
}

static const RecordedEvent *nth_bad(const Recorder *recorder, size_t index) {
    size_t seen = 0;
    for (size_t i = 0; i < recorder->count; ++i) {
        if (recorder->events[i].kind == ZFN_RECORD_BAD_PACKET) {
            if (seen == index) return &recorder->events[i];
            ++seen;
        }
    }
    return NULL;
}

static BlockSpec raw_block(uint32_t size, const uint8_t *payload) {
    BlockSpec block = {0};
    block.type = 0;
    block.size = size;
    block.payload = payload;
    block.payload_length = payload ? size : 0;
    return block;
}

static BlockSpec rle_block(uint32_t repeated_size, uint8_t value) {
    BlockSpec block = {0};
    block.type = 1;
    block.size = repeated_size;
    block.rle_byte = value;
    return block;
}

static BlockSpec compressed_block(uint32_t encoded_size, const uint8_t *payload) {
    BlockSpec block = {0};
    block.type = 2;
    block.size = encoded_size;
    block.payload = payload;
    block.payload_length = encoded_size;
    return block;
}

static void test_header_fields(void) {
    Blob blob = {0};
    BlockSpec zero_raw = raw_block(0, NULL);

    FrameSpec empty_no_check = {0};
    empty_no_check.descriptor = 0x20;
    empty_no_check.write_content_size = 1;
    empty_no_check.content_size_bytes = 1;
    empty_no_check.content_size_wire = 0;
    empty_no_check.blocks = &zero_raw;
    empty_no_check.block_count = 1;
    build_frame(&blob, &empty_no_check);
    check_chunk_invariance(&blob, "empty-no-check");
    RunResult run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 1);
    const zfn_frame_info *frame = &nth_frame(&run.recorder, 0)->frame;
    CHECK(frame->start_offset == 0);
    CHECK(frame->end_offset == 9);
    CHECK(frame->block_count == 1);
    CHECK(frame->raw_block_count == 1);
    CHECK((frame->flags & ZFN_FRAME_FLAG_EMPTY) != 0);
    CHECK((frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_SIZE) != 0);
    CHECK(frame->content_size == 0);
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    FrameSpec empty_check = {0};
    empty_check.descriptor = 0x24;
    empty_check.write_content_size = 1;
    empty_check.content_size_bytes = 1;
    empty_check.content_size_wire = 0;
    empty_check.write_checksum = 1;
    empty_check.checksum = 0x51D8E999u;
    empty_check.blocks = &zero_raw;
    empty_check.block_count = 1;
    build_frame(&blob, &empty_check);
    run = run_bytes(blob.data, blob.length, 3);
    frame = &nth_frame(&run.recorder, 0)->frame;
    CHECK(frame->end_offset == 13);
    CHECK((frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM) != 0);
    CHECK(frame->content_checksum == 0x51D8E999u);
    CHECK((frame->flags & ZFN_FRAME_FLAG_EMPTY) != 0);
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    uint8_t payload[4] = {'z', 'f', 'n', '!'};
    BlockSpec hello = raw_block(4, payload);
    FrameSpec window = {0};
    window.descriptor = 0x00;
    window.write_window = 1;
    window.window = 0x07;
    window.blocks = &hello;
    window.block_count = 1;
    build_frame(&blob, &window);
    run = run_bytes(blob.data, blob.length, 1);
    frame = &nth_frame(&run.recorder, 0)->frame;
    CHECK(frame->window_size == 1920);
    CHECK(frame->window_log == 10);
    CHECK(frame->end_offset == 13);
    CHECK(frame->encoded_block_payload_bytes == 4);
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    FrameSpec max_window = {0};
    max_window.descriptor = 0x00;
    max_window.write_window = 1;
    max_window.window = 0xF8;
    max_window.blocks = &zero_raw;
    max_window.block_count = 1;
    build_frame(&blob, &max_window);
    run = run_bytes(blob.data, blob.length, 2);
    frame = &nth_frame(&run.recorder, 0)->frame;
    CHECK(frame->window_size == UINT64_C(1) << 41);
    run_free(&run);
    blob_free(&blob);

    static const struct {
        uint8_t descriptor;
        size_t did_size;
        uint32_t did;
    } dictionary_cases[] = {
        {0x01, 1, 255},
        {0x02, 2, 0x1234},
        {0x03, 4, 0x12345678u},
    };
    for (size_t i = 0; i < sizeof(dictionary_cases) / sizeof(dictionary_cases[0]); ++i) {
        blob = (Blob){0};
        FrameSpec dict = {0};
        dict.descriptor = dictionary_cases[i].descriptor;
        dict.write_window = 1;
        dict.window = 0x00;
        dict.write_dictionary = 1;
        dict.dictionary_size = dictionary_cases[i].did_size;
        dict.dictionary_id = dictionary_cases[i].did;
        dict.blocks = &zero_raw;
        dict.block_count = 1;
        build_frame(&blob, &dict);
        run = run_bytes(blob.data, blob.length, 1);
        frame = &nth_frame(&run.recorder, 0)->frame;
        CHECK((frame->flags & ZFN_FRAME_FLAG_HAS_DICTIONARY_ID) != 0);
        CHECK(frame->dictionary_id == dictionary_cases[i].did);
        run_free(&run);
        blob_free(&blob);
    }

    static const struct {
        uint8_t descriptor;
        size_t fcs_size;
        uint64_t wire;
        uint64_t expected;
    } fcs_cases[] = {
        {0x20, 1, 255, 255},
        {0x60, 2, 44, 300},
        {0xA0, 4, 0x12345678u, 0x12345678u},
        {0xE0, 8, UINT64_C(0x123456789ABCDEF0), UINT64_C(0x123456789ABCDEF0)},
    };
    for (size_t i = 0; i < sizeof(fcs_cases) / sizeof(fcs_cases[0]); ++i) {
        blob = (Blob){0};
        FrameSpec fcs = {0};
        fcs.descriptor = fcs_cases[i].descriptor;
        fcs.write_content_size = 1;
        fcs.content_size_bytes = fcs_cases[i].fcs_size;
        fcs.content_size_wire = fcs_cases[i].wire;
        fcs.blocks = &zero_raw;
        fcs.block_count = 1;
        build_frame(&blob, &fcs);
        run = run_bytes(blob.data, blob.length, 1);
        frame = &nth_frame(&run.recorder, 0)->frame;
        CHECK(frame->content_size == fcs_cases[i].expected);
        if (fcs_cases[i].descriptor == 0x20 || fcs_cases[i].descriptor & 0x20) {
            CHECK(frame->window_size == fcs_cases[i].expected);
        }
        run_free(&run);
        blob_free(&blob);
    }
}

static void test_blocks_concat_duplicates_skippable(void) {
    Blob blob = {0};
    uint8_t raw_payload[100];
    uint8_t compressed_payload[12] = {'c', 'o', 'm', 'p', '-', 'b', 'l', 'o', 'c', 'k', '0', '1'};
    for (size_t i = 0; i < sizeof(raw_payload); ++i) raw_payload[i] = (uint8_t)i;
    BlockSpec blocks[3] = {
        raw_block(100, raw_payload),
        rle_block(1000, 0x7E),
        compressed_block(12, compressed_payload),
    };
    FrameSpec multi = {0};
    multi.descriptor = 0x64;
    multi.write_content_size = 1;
    multi.content_size_bytes = 2;
    multi.content_size_wire = 300 - 256;
    multi.write_checksum = 1;
    multi.checksum = 0xAABBCCDDu;
    multi.blocks = blocks;
    multi.block_count = 3;
    build_frame(&blob, &multi);
    check_chunk_invariance(&blob, "multi-block");
    RunResult run = run_bytes(blob.data, blob.length, 1);
    const zfn_frame_info *frame = &nth_frame(&run.recorder, 0)->frame;
    CHECK(frame->block_count == 3);
    CHECK(frame->raw_block_count == 1);
    CHECK(frame->rle_block_count == 1);
    CHECK(frame->compressed_block_count == 1);
    CHECK(frame->encoded_block_payload_bytes == 100 + 1 + 12);
    CHECK(frame->content_checksum == 0xAABBCCDDu);
    uint64_t multi_length = frame->length;
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    uint8_t aa[2] = {'A', 'A'};
    BlockSpec aa_block = raw_block(2, aa);
    FrameSpec a_frame = {0};
    a_frame.descriptor = 0x20;
    a_frame.write_content_size = 1;
    a_frame.content_size_bytes = 1;
    a_frame.content_size_wire = 2;
    a_frame.blocks = &aa_block;
    a_frame.block_count = 1;
    build_frame(&blob, &a_frame);
    build_frame(&blob, &a_frame);
    uint8_t cc[2] = {'C', 'C'};
    BlockSpec cc_block = raw_block(2, cc);
    FrameSpec c_frame = a_frame;
    c_frame.content_size_wire = 2;
    c_frame.blocks = &cc_block;
    build_frame(&blob, &c_frame);
    check_chunk_invariance(&blob, "duplicate-and-next");
    run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 3);
    CHECK(nth_frame(&run.recorder, 0)->frame.duplicate_of_index == 0);
    CHECK((nth_frame(&run.recorder, 1)->frame.flags & ZFN_FRAME_FLAG_DUPLICATE) != 0);
    CHECK(nth_frame(&run.recorder, 1)->frame.duplicate_of_index == 1);
    CHECK((nth_frame(&run.recorder, 2)->frame.flags & ZFN_FRAME_FLAG_DUPLICATE) == 0);
    CHECK(nth_frame(&run.recorder, 2)->frame.start_offset == 2 * 11u);
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    blob_magic_skippable(&blob, 0x00);
    blob_le32(&blob, 8);
    blob_put(&blob, "metadata", 8);
    uint8_t tiny[3] = {'a', 'b', 'c'};
    BlockSpec tiny_block = raw_block(3, tiny);
    FrameSpec tiny_frame = {0};
    tiny_frame.descriptor = 0x20;
    tiny_frame.write_content_size = 1;
    tiny_frame.content_size_bytes = 1;
    tiny_frame.content_size_wire = 3;
    tiny_frame.blocks = &tiny_block;
    tiny_frame.block_count = 1;
    build_frame(&blob, &tiny_frame);
    blob_magic_skippable(&blob, 0x0F);
    blob_le32(&blob, 3);
    blob_put(&blob, "xyz", 3);
    check_chunk_invariance(&blob, "skippable-around");
    run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 3);
    CHECK(nth_frame(&run.recorder, 0)->frame.kind == ZFN_KIND_SKIPPABLE);
    CHECK(nth_frame(&run.recorder, 0)->frame.skippable_payload_size == 8);
    CHECK(nth_frame(&run.recorder, 1)->frame.kind == ZFN_KIND_ZSTD);
    CHECK(nth_frame(&run.recorder, 2)->frame.kind == ZFN_KIND_SKIPPABLE);
    CHECK(nth_frame(&run.recorder, 2)->frame.skippable_payload_size == 3);
    CHECK(nth_frame(&run.recorder, 1)->frame.start_offset == 16);
    run_free(&run);
    blob_free(&blob);

    (void)multi_length;
}

static void test_recovery(void) {
    Blob blob = {0};
    uint8_t a_payload[1] = {'A'};
    uint8_t c_payload[1] = {'C'};
    BlockSpec a_block = raw_block(1, a_payload);
    BlockSpec c_block = raw_block(1, c_payload);
    FrameSpec a_frame = {0};
    a_frame.descriptor = 0x20;
    a_frame.write_content_size = 1;
    a_frame.content_size_bytes = 1;
    a_frame.content_size_wire = 1;
    a_frame.blocks = &a_block;
    a_frame.block_count = 1;
    FrameSpec c_frame = a_frame;
    c_frame.blocks = &c_block;

    build_frame(&blob, &a_frame);
    size_t garbage_start = blob.length;
    CHECK(garbage_start == 10);
    uint8_t garbage[48];
    for (size_t i = 0; i < sizeof(garbage); ++i) garbage[i] = (uint8_t)((i * 37 + 7) & 0xFF);
    blob_put(&blob, garbage, sizeof(garbage));
    size_t c_start = blob.length;
    build_frame(&blob, &c_frame);
    check_chunk_invariance(&blob, "recovery-garbage");
    RunResult run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 3);
    const RecordedEvent *bad = nth_bad(&run.recorder, 0);
    CHECK(bad != NULL);
    CHECK(bad->bad.start_offset == 10);
    CHECK(bad->bad.end_offset == c_start);
    CHECK(bad->bad.code == ZFN_ERROR_INVALID_MAGIC);
    CHECK(nth_frame(&run.recorder, 0)->frame.start_offset == 0);
    CHECK(nth_frame(&run.recorder, 1)->frame.start_offset == c_start);
    CHECK((nth_frame(&run.recorder, 0)->frame.flags &
           ZFN_FRAME_FLAG_RECOVERED) == 0);
    CHECK((nth_frame(&run.recorder, 1)->frame.flags &
           ZFN_FRAME_FLAG_RECOVERED) != 0);
    CHECK(bad->bad.next_frame_index == 2);
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    build_frame(&blob, &a_frame);
    size_t reserved_start = blob.length;
    blob_magic_zstd(&blob);
    blob_u8(&blob, 0x00);
    blob_u8(&blob, 0x00);
    blob_le24(&blob, 0x07);
    uint8_t junk[16];
    memset(junk, 0x5A, sizeof(junk));
    blob_put(&blob, junk, sizeof(junk));
    size_t reserved_c_start = blob.length;
    build_frame(&blob, &c_frame);
    check_chunk_invariance(&blob, "recovery-reserved");
    run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 3);
    bad = nth_bad(&run.recorder, 0);
    CHECK(bad->bad.start_offset == reserved_start);
    CHECK(bad->bad.end_offset == reserved_c_start);
    CHECK(bad->bad.code == ZFN_ERROR_RESERVED_BLOCK_TYPE);
    CHECK(bad->bad.error_offset == reserved_start + 6);
    CHECK(nth_frame(&run.recorder, 1)->frame.start_offset == reserved_c_start);
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    build_frame(&blob, &a_frame);
    size_t forged_bad_start = blob.length;
    uint8_t prefix[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    blob_put(&blob, prefix, sizeof(prefix));
    size_t forged_start = blob.length;
    blob_magic_zstd(&blob);
    blob_u8(&blob, 0x08);
    uint8_t forged_junk[24];
    memset(forged_junk, 0xA5, sizeof(forged_junk));
    blob_put(&blob, forged_junk, sizeof(forged_junk));
    size_t forged_c_start = blob.length;
    build_frame(&blob, &c_frame);
    check_chunk_invariance(&blob, "recovery-forged");
    run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 3);
    bad = nth_bad(&run.recorder, 0);
    CHECK(bad->bad.start_offset == forged_bad_start);
    CHECK(bad->bad.end_offset == forged_c_start);
    CHECK(bad->bad.rejected_candidates >= 1);
    CHECK(nth_frame(&run.recorder, 1)->frame.start_offset == forged_c_start);
    for (size_t i = 0; i < run.recorder.count; ++i) {
        const RecordedEvent *event = &run.recorder.events[i];
        if (event->kind == ZFN_RECORD_FRAME) {
            CHECK(event->frame.start_offset != forged_start);
        }
    }
    run_free(&run);
    blob_free(&blob);

    blob = (Blob){0};
    build_frame(&blob, &a_frame);
    size_t oversize_bad_start = blob.length;
    blob_magic_zstd(&blob);
    blob_u8(&blob, 0x00);
    blob_u8(&blob, 0x00);
    blob_u8(&blob, 0xFF);
    blob_u8(&blob, 0xFF);
    blob_u8(&blob, 0xFF);
    size_t oversize_c_start = blob.length;
    build_frame(&blob, &c_frame);
    check_chunk_invariance(&blob, "recovery-oversize-unknown");
    run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 3);
    bad = nth_bad(&run.recorder, 0);
    CHECK(bad->bad.start_offset == oversize_bad_start);
    CHECK(bad->bad.end_offset == oversize_c_start);
    CHECK(bad->bad.code == ZFN_ERROR_RESERVED_BLOCK_TYPE);
    CHECK(nth_frame(&run.recorder, 1)->frame.start_offset == oversize_c_start);
    run_free(&run);
    blob_free(&blob);

    /*
     * The rejected descriptor byte is also the first byte of the adjacent
     * next magic. Recovery must retain the three preceding bytes and find
     * that next frame at its true offset instead of restarting after it.
     */
    blob = (Blob){0};
    blob_magic_zstd(&blob);
    size_t overlap_next_start = blob.length;
    CHECK(overlap_next_start == 4);
    build_frame(&blob, &c_frame);
    check_chunk_invariance(&blob, "recovery-overlapping-magic");
    run = run_bytes(blob.data, blob.length, 1);
    CHECK(run.recorder.count == 2);
    bad = nth_bad(&run.recorder, 0);
    CHECK(bad != NULL);
    CHECK(bad->bad.start_offset == 0);
    CHECK(bad->bad.end_offset == overlap_next_start);
    CHECK(bad->bad.code == ZFN_ERROR_RESERVED_HEADER_BIT);
    const RecordedEvent *overlap_frame = nth_frame(&run.recorder, 0);
    CHECK(overlap_frame != NULL);
    CHECK(overlap_frame->frame.start_offset == overlap_next_start);
    CHECK(overlap_frame->frame.end_offset == blob.length);
    CHECK((overlap_frame->frame.flags & ZFN_FRAME_FLAG_RECOVERED) != 0);
    run_free(&run);
    blob_free(&blob);
}

static void test_truncation_matrix(void) {
    Blob blob = {0};
    uint8_t first_payload[64];
    uint8_t second_payload[19] = "opaque-compressed!!";
    for (size_t i = 0; i < sizeof(first_payload); ++i) first_payload[i] = (uint8_t)(i * 3);
    BlockSpec blocks[2] = {
        raw_block(64, first_payload),
        compressed_block(19, second_payload),
    };
    FrameSpec frame = {0};
    frame.descriptor = 0x64;
    frame.write_content_size = 1;
    frame.content_size_bytes = 2;
    frame.content_size_wire = 44;
    frame.write_checksum = 1;
    frame.checksum = 0x12345678u;
    frame.blocks = blocks;
    frame.block_count = 2;
    build_frame(&blob, &frame);

    for (size_t cut = 1; cut < blob.length; ++cut) {
        RunResult whole = run_bytes(blob.data, cut, 0);
        RunResult bytewise = run_bytes(blob.data, cut, 1);
        char *base = canonical_records(&whole.recorder);
        char *actual = canonical_records(&bytewise.recorder);
        CHECK(strcmp(base, actual) == 0);
        CHECK(whole.finish_status != ZFN_OK);
        CHECK(bytewise.finish_status == whole.finish_status);
        CHECK(whole.recorder.count == 1);
        CHECK(whole.recorder.events[0].kind == ZFN_RECORD_BAD_PACKET);
        CHECK(whole.recorder.events[0].bad.end_offset == cut);
        free(base);
        free(actual);
        run_free(&whole);
        run_free(&bytewise);
    }
    blob_free(&blob);
}

static void test_resource_and_api(void) {
    CHECK(zfn_navigator_size() < ZFN_NAVIGATOR_LIMIT_BYTES);
    zfn_options options;
    zfn_options_default(&options);
    zfn_navigator *navigator = zfn_create(&options);
    CHECK(navigator != NULL);
    zfn_stats stats = {0};
    zfn_stats_get(navigator, &stats);
    CHECK(stats.bytes_fed == 0);
    CHECK(zfn_feed(navigator, NULL, 0) == ZFN_OK);
    CHECK(zfn_finish(navigator) == ZFN_OK);
    CHECK(zfn_finish(navigator) == ZFN_OK);
    zfn_destroy(navigator);

    static const uint8_t empty_stream[1] = {0};
    CHECK(zfn_scan_buffer(empty_stream, 0, NULL) == ZFN_OK);
    CHECK(strcmp(zfn_status_name(ZFN_OK), "ok") == 0);
    CHECK(strcmp(zfn_error_name(ZFN_ERROR_RESERVED_BLOCK_TYPE),
                 "reserved_block_type") == 0);
}

int main(void) {
    test_header_fields();
    test_blocks_concat_duplicates_skippable();
    test_recovery();
    test_truncation_matrix();
    test_resource_and_api();
    printf("ZFN_TEST_SUMMARY checks=%d failures=%d navigator_size=%zu limit=%u\n",
           g_checks, g_failures, zfn_navigator_size(),
           (unsigned)ZFN_NAVIGATOR_LIMIT_BYTES);
    return g_failures == 0 ? 0 : 1;
}
