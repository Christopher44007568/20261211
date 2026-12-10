#ifndef QPACK_INTERNAL_H
#define QPACK_INTERNAL_H

#include "qpack/qpack.h"

#include <stddef.h>
#include <stdint.h>

#define QPACK_HTTP_ERROR_DECOMPRESSION 0x0200
#define QPACK_HTTP_ERROR_ENCODER_STREAM 0x0201

typedef struct QpackStaticEntry {
    const uint8_t *name;
    const uint8_t *value;
    uint32_t name_len;
    uint32_t value_len;
} QpackStaticEntry;

extern const QpackStaticEntry qpack_static_table[];
extern const size_t qpack_static_count;

typedef struct QpackHuffNode {
    int32_t child[2];
    int32_t symbol;
} QpackHuffNode;

extern const QpackHuffNode qpack_huff_nodes[];
extern const size_t qpack_huff_node_count;

int qpack_huffman_decode(const uint8_t *input,
                         size_t input_len,
                         uint8_t *output,
                         size_t output_cap,
                         size_t *output_len,
                         QpackReason *reason);

typedef struct QpackBuffer {
    uint8_t *data;
    size_t len;
    size_t cap;
} QpackBuffer;

int qpack_buffer_reserve(QpackConn *conn,
                         QpackBuffer *buffer,
                         size_t needed);

int qpack_buffer_append(QpackConn *conn,
                        QpackBuffer *buffer,
                        const uint8_t *bytes,
                        size_t len);

typedef struct QpackEntry {
    char *name;
    char *value;
    uint32_t name_len;
    uint32_t value_len;
    uint32_t entry_size;
    uint64_t absolute_index;
} QpackEntry;

typedef struct QpackPendingBlock {
    uint64_t stream_id;
    uint64_t required_insert_count;
    uint8_t *block;
    size_t block_len;
    int blocked;
} QpackPendingBlock;

typedef struct QpackOwnedString {
    uint8_t *data;
    size_t size;
} QpackOwnedString;

typedef struct QpackStageBlock {
    uint8_t *data;
    size_t capacity;
    size_t length;
    struct QpackStageBlock *next;
} QpackStageBlock;

struct QpackConn {
    QpackConfig config;
    QpackError error;

    uint64_t insert_count;
    uint64_t dropped_count;
    uint32_t table_capacity;
    uint32_t table_size;

    QpackEntry *table_slots;
    size_t table_slot_cap;
    size_t table_head;
    size_t table_count;

    QpackPendingBlock *pending;
    size_t pending_count;
    size_t pending_cap;

    uint8_t *decoder_output;
    size_t decoder_len;
    size_t decoder_cap;

    uint8_t *encoder_tail;
    size_t encoder_tail_len;
    size_t encoder_tail_cap;

    QpackField *stage_fields;
    size_t stage_count;
    size_t stage_cap;
    QpackOwnedString *stage_owned;
    size_t stage_owned_count;
    size_t stage_owned_cap;
    QpackStageBlock *stage_arena;
    QpackStageBlock *stage_arena_tail;

    size_t memory_live;
    size_t memory_peak;
    int failed;
};

typedef struct QpackCursor {
    const uint8_t *data;
    size_t len;
    size_t pos;
} QpackCursor;

typedef struct QpackStringView {
    const uint8_t *data;
    size_t len;
    int huffman;
} QpackStringView;

QpackStatus qpack_cursor_u8(QpackCursor *cursor, uint8_t *value);
QpackStatus qpack_decode_prefix_first(QpackCursor *cursor,
                                     uint8_t first,
                                     unsigned prefix_bits,
                                     uint64_t *value,
                                     QpackReason *reason);
QpackStatus qpack_read_prefix(QpackCursor *cursor,
                              unsigned prefix_bits,
                              uint64_t *value,
                              QpackReason *reason);
QpackStatus qpack_read_string(QpackConn *conn,
                              QpackCursor *cursor,
                              uint8_t first_byte,
                              int has_first_byte,
                              unsigned length_prefix_bits,
                              unsigned huffman_shift,
                              QpackBuffer *huffman_storage,
                              QpackStringView *result);
void qpack_free_entry(QpackConn *conn, QpackEntry *entry);

void qpack_set_error(QpackConn *conn,
                     QpackStatus status,
                     QpackReason reason,
                     uint64_t stream_id,
                     size_t offset,
                     uint64_t required,
                     const char *message);

void qpack_stage_reset(QpackConn *conn);

QpackStatus qpack_decode_block_internal(QpackConn *conn,
                                        uint64_t stream_id,
                                        const uint8_t *block,
                                        size_t len,
                                        QpackFieldSet *out);

QpackStatus qpack_process_encoder_bytes(QpackConn *conn,
                                         const uint8_t *data,
                                         size_t len);

int qpack_append_decoder_bytes(QpackConn *conn,
                               const uint8_t *bytes,
                               size_t len);

int qpack_append_prefixed_integer(QpackConn *conn,
                                  QpackBuffer *output,
                                  uint8_t leading_bits,
                                  unsigned prefix_bits,
                                  uint64_t value);

QpackStatus qpack_cancel_stream_internal(QpackConn *conn, uint64_t stream_id);
QpackStatus qpack_feed_header_internal(QpackConn *conn,
                                     uint64_t stream_id,
                                     const uint8_t *block,
                                     size_t len,
                                     QpackFieldSet *out);
QpackStatus qpack_resume_header_internal(QpackConn *conn,
                                         uint64_t stream_id,
                                         QpackFieldSet *out);

void *qpack_alloc(QpackConn *conn, size_t size);
void *qpack_realloc_accounted(QpackConn *conn,
                              void *ptr,
                              size_t old_size,
                              size_t new_size);
void qpack_free_accounted(QpackConn *conn, void *ptr, size_t size);

QpackEntry *qpack_table_resolve_absolute(const QpackConn *conn,
                                        uint64_t absolute_index);
QpackStatus qpack_table_set_capacity(QpackConn *conn, uint32_t capacity);
QpackStatus qpack_table_add(QpackConn *conn,
                           const uint8_t *name,
                           size_t name_len,
                           const uint8_t *value,
                           size_t value_len);

#endif
