#include "qpack/qpack.h"
#include "qpack_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void qpack_config_default(QpackConfig *config)
{
    if (config == NULL) {
        return;
    }
    memset(config, 0, sizeof(*config));
    config->max_table_capacity = 4096;
    config->max_blocked_streams = 16;
    config->max_block_bytes = 65536;
    config->max_field_section_bytes = 65536;
    config->memory_limit_bytes = 0;
}

void *qpack_alloc(QpackConn *conn, size_t size)
{
    if (size == 0) {
        size = 1;
    }
    if (conn->config.memory_limit_bytes != 0 &&
        conn->memory_live + size > conn->config.memory_limit_bytes) {
        return NULL;
    }
    void *ptr = malloc(size);
    if (ptr == NULL) {
        return NULL;
    }
    conn->memory_live += size;
    if (conn->memory_live > conn->memory_peak) {
        conn->memory_peak = conn->memory_live;
    }
    return ptr;
}

void *qpack_realloc_accounted(QpackConn *conn,
                              void *ptr,
                              size_t old_size,
                              size_t new_size)
{
    if (new_size < old_size) {
        void *result = realloc(ptr, new_size);
        if (result != NULL) {
            conn->memory_live -= old_size - new_size;
        }
        return result;
    }
    if (conn->config.memory_limit_bytes != 0 &&
        conn->memory_live - old_size + new_size > conn->config.memory_limit_bytes) {
        return NULL;
    }
    void *result = realloc(ptr, new_size);
    if (result == NULL) {
        return NULL;
    }
    conn->memory_live += new_size - old_size;
    if (conn->memory_live > conn->memory_peak) {
        conn->memory_peak = conn->memory_live;
    }
    return result;
}

void qpack_free_accounted(QpackConn *conn, void *ptr, size_t size)
{
    if (ptr == NULL) {
        return;
    }
    free(ptr);
    if (conn->memory_live >= size) {
        conn->memory_live -= size;
    } else {
        conn->memory_live = 0;
    }
}

int qpack_buffer_reserve(QpackConn *conn, QpackBuffer *buffer, size_t needed)
{
    if (needed <= buffer->cap) {
        return 0;
    }
    size_t new_cap = buffer->cap == 0 ? 1024 : buffer->cap;
    if (new_cap < needed) {
        new_cap = needed;
    }
    if (new_cap < buffer->cap * 2 && buffer->cap != 0) {
        new_cap = buffer->cap * 2;
    }
    uint8_t *new_data = qpack_realloc_accounted(conn, buffer->data,
                                                buffer->cap, new_cap);
    if (new_data == NULL) {
        return -1;
    }
    buffer->data = new_data;
    buffer->cap = new_cap;
    return 0;
}

int qpack_buffer_append(QpackConn *conn,
                        QpackBuffer *buffer,
                        const uint8_t *bytes,
                        size_t len)
{
    if (len == 0) {
        return 0;
    }
    if (qpack_buffer_reserve(conn, buffer, buffer->len + len) != 0) {
        return -1;
    }
    memcpy(buffer->data + buffer->len, bytes, len);
    buffer->len += len;
    return 0;
}

int qpack_append_decoder_bytes(QpackConn *conn,
                               const uint8_t *bytes,
                               size_t len)
{
    if (len == 0) {
        return 0;
    }
    if (conn->decoder_len + len > conn->decoder_cap) {
        size_t new_cap = conn->decoder_cap == 0 ? 256 : conn->decoder_cap;
        size_t required = conn->decoder_len + len;
        if (new_cap < required) {
            new_cap = required;
        }
        while (new_cap < required && new_cap * 2 > new_cap) {
            new_cap *= 2;
        }
        uint8_t *new_output = qpack_realloc_accounted(
            conn, conn->decoder_output, conn->decoder_cap, new_cap);
        if (new_output == NULL) {
            return -1;
        }
        conn->decoder_output = new_output;
        conn->decoder_cap = new_cap;
    }
    memcpy(conn->decoder_output + conn->decoder_len, bytes, len);
    conn->decoder_len += len;
    return 0;
}

int qpack_append_prefixed_integer(QpackConn *conn,
                                  QpackBuffer *output,
                                  uint8_t leading_bits,
                                  unsigned prefix_bits,
                                  uint64_t value)
{
    uint64_t prefix_max = (1ULL << prefix_bits) - 1;
    uint8_t first;
    int rc;

    if (value <= prefix_max) {
        first = (uint8_t)(leading_bits | (uint8_t)value);
        return qpack_buffer_append(conn, output, &first, 1);
    }

    first = (uint8_t)(leading_bits | (uint8_t)prefix_max);
    if (qpack_buffer_append(conn, output, &first, 1) != 0) {
        return -1;
    }

    uint64_t remaining = value - prefix_max;
    unsigned shift = 0;
    do {
        uint8_t byte = (uint8_t)(remaining & 0x7f);
        remaining >>= 7;
        if (remaining != 0) {
            byte |= 0x80;
        }
        rc = qpack_buffer_append(conn, output, &byte, 1);
        if (rc != 0) {
            return -1;
        }
        shift += 7;
    } while (remaining != 0 && shift < 64);

    return 0;
}

void qpack_set_error(QpackConn *conn,
                     QpackStatus status,
                     QpackReason reason,
                     uint64_t stream_id,
                     size_t offset,
                     uint64_t required,
                     const char *message)
{
    if (conn == NULL) {
        return;
    }
    conn->error.status = (int)status;
    conn->error.reason = (int)reason;
    conn->error.stream_id = stream_id;
    conn->error.offset = offset;
    conn->error.required_insert_count = required;
    if (message != NULL) {
        snprintf(conn->error.message, sizeof(conn->error.message), "%s", message);
    } else {
        conn->error.message[0] = '\0';
    }
    if (status == QPACK_ERR_ENCODER_STREAM) {
        conn->failed = 1;
    }
}

const QpackError *qpack_conn_error(const QpackConn *conn)
{
    return conn != NULL ? &conn->error : NULL;
}

static void free_entry(QpackConn *conn, QpackEntry *entry)
{
    qpack_free_accounted(conn, entry->name, entry->name_len + 1);
    qpack_free_accounted(conn, entry->value, entry->value_len + 1);
}

QpackConn *qpack_conn_new(const QpackConfig *config)
{
    QpackConfig effective;
    QpackConn *conn;

    if (config == NULL) {
        qpack_config_default(&effective);
    } else {
        effective = *config;
        if (effective.max_block_bytes == 0) {
            effective.max_block_bytes = 65536;
        }
        if (effective.max_field_section_bytes == 0) {
            effective.max_field_section_bytes = 65536;
        }
    }

    conn = calloc(1, sizeof(*conn));
    if (conn == NULL) {
        return NULL;
    }
    conn->config = effective;
    conn->memory_live = sizeof(*conn);
    conn->memory_peak = sizeof(*conn);

    conn->table_slot_cap = (size_t)effective.max_table_capacity / 32;
    if (conn->table_slot_cap == 0) {
        conn->table_slot_cap = 1;
    }
    conn->table_slots = qpack_alloc(conn, conn->table_slot_cap * sizeof(QpackEntry));
    if (conn->table_slots == NULL) {
        free(conn);
        return NULL;
    }
    memset(conn->table_slots, 0, conn->table_slot_cap * sizeof(QpackEntry));

    conn->stage_cap = 32;
    conn->stage_fields = qpack_alloc(conn, conn->stage_cap * sizeof(QpackField));
    if (conn->stage_fields == NULL) {
        qpack_free_accounted(conn, conn->table_slots,
                             conn->table_slot_cap * sizeof(QpackEntry));
        free(conn);
        return NULL;
    }
    memset(conn->stage_fields, 0, conn->stage_cap * sizeof(QpackField));

    conn->stage_owned_cap = 16;
    conn->stage_owned = qpack_alloc(conn,
                                   conn->stage_owned_cap * sizeof(QpackOwnedString));
    if (conn->stage_owned == NULL) {
        qpack_free_accounted(conn, conn->stage_fields,
                             conn->stage_cap * sizeof(QpackField));
        qpack_free_accounted(conn, conn->table_slots,
                             conn->table_slot_cap * sizeof(QpackEntry));
        free(conn);
        return NULL;
    }
    memset(conn->stage_owned, 0, conn->stage_owned_cap * sizeof(QpackOwnedString));

    return conn;
}

void qpack_conn_free(QpackConn *conn)
{
    size_t i;
    if (conn == NULL) {
        return;
    }

    for (i = 0; i < conn->table_count; i++) {
        size_t slot = (conn->table_head + i) % conn->table_slot_cap;
        free_entry(conn, &conn->table_slots[slot]);
    }
    qpack_free_accounted(conn, conn->table_slots,
                         conn->table_slot_cap * sizeof(QpackEntry));

    for (i = 0; i < conn->pending_count; i++) {
        qpack_free_accounted(conn, conn->pending[i].block,
                             conn->pending[i].block_len);
    }
    qpack_free_accounted(conn, conn->pending,
                         conn->pending_cap * sizeof(QpackPendingBlock));

    qpack_free_accounted(conn, conn->decoder_output, conn->decoder_cap);
    qpack_free_accounted(conn, conn->encoder_tail, conn->encoder_tail_cap);
    qpack_free_accounted(conn, conn->stage_fields,
                         conn->stage_cap * sizeof(QpackField));
    for (i = 0; i < conn->stage_owned_count; i++) {
        qpack_free_accounted(conn, conn->stage_owned[i].data,
                             conn->stage_owned[i].size);
    }
    qpack_free_accounted(conn, conn->stage_owned,
                         conn->stage_owned_cap * sizeof(QpackOwnedString));
    QpackStageBlock *stage_block = conn->stage_arena;
    while (stage_block != NULL) {
        QpackStageBlock *next = stage_block->next;
        qpack_free_accounted(conn, stage_block->data, stage_block->capacity);
        qpack_free_accounted(conn, stage_block, sizeof(*stage_block));
        stage_block = next;
    }
    free(conn);
}

QpackStatus qpack_conn_take_decoder(QpackConn *conn,
                                    uint8_t *out,
                                    size_t capacity,
                                    size_t *out_len)
{
    if (conn == NULL || out_len == NULL) {
        return QPACK_ERR_ARGUMENT;
    }
    if (capacity < conn->decoder_len) {
        *out_len = conn->decoder_len;
        return QPACK_ERR_ARGUMENT;
    }
    if (conn->decoder_len != 0) {
        memcpy(out, conn->decoder_output, conn->decoder_len);
    }
    *out_len = conn->decoder_len;
    conn->decoder_len = 0;
    return QPACK_OK;
}

size_t qpack_conn_memory_bytes(const QpackConn *conn)
{
    return conn != NULL ? conn->memory_live : 0;
}

size_t qpack_conn_memory_peak_bytes(const QpackConn *conn)
{
    return conn != NULL ? conn->memory_peak : 0;
}

uint64_t qpack_conn_insert_count(const QpackConn *conn)
{
    return conn != NULL ? conn->insert_count : 0;
}

size_t qpack_conn_dynamic_table_size(const QpackConn *conn)
{
    return conn != NULL ? conn->table_size : 0;
}

uint32_t qpack_conn_dynamic_table_capacity(const QpackConn *conn)
{
    return conn != NULL ? conn->table_capacity : 0;
}

size_t qpack_conn_pending_count(const QpackConn *conn)
{
    return conn != NULL ? conn->pending_count : 0;
}

const char *qpack_status_name(QpackStatus status)
{
    switch (status) {
    case QPACK_OK: return "ok";
    case QPACK_BLOCKED: return "blocked";
    case QPACK_ERR_ARGUMENT: return "argument";
    case QPACK_ERR_TRUNCATED: return "truncated";
    case QPACK_ERR_INTEGER: return "integer";
    case QPACK_ERR_STRING: return "string";
    case QPACK_ERR_HUFFMAN: return "huffman";
    case QPACK_ERR_STATIC_INDEX: return "invalid_static_index";
    case QPACK_ERR_DYNAMIC_INDEX: return "invalid_dynamic_index";
    case QPACK_ERR_EVICTED: return "entry_evicted";
    case QPACK_ERR_RIC: return "required_insert_count";
    case QPACK_ERR_BASE: return "base";
    case QPACK_ERR_CAPACITY: return "capacity";
    case QPACK_ERR_ENTRY_TOO_LARGE: return "entry_too_large";
    case QPACK_ERR_BLOCKED_LIMIT: return "blocked_streams_limit";
    case QPACK_ERR_STREAM_EXISTS: return "stream_exists";
    case QPACK_ERR_NO_PENDING: return "no_pending_block";
    case QPACK_ERR_MEMORY: return "memory_limit";
    case QPACK_ERR_TOO_LARGE: return "too_large";
    case QPACK_ERR_PROTOCOL: return "protocol";
    case QPACK_ERR_ENCODER_STREAM: return "encoder_stream_error";
    case QPACK_ERR_DECOMPRESSION: return "decompression_failed";
    default: return "unknown";
    }
}

const char *qpack_reason_name(QpackReason reason)
{
    switch (reason) {
    case QPACK_REASON_NONE: return "none";
    case QPACK_REASON_TRUNCATED: return "truncated";
    case QPACK_REASON_INTEGER_OVERFLOW: return "integer_overflow";
    case QPACK_REASON_STRING_TOO_LONG: return "string_too_long";
    case QPACK_REASON_HUFFMAN: return "huffman_invalid";
    case QPACK_REASON_INVALID_STATIC_INDEX: return "invalid_static_index";
    case QPACK_REASON_INVALID_DYNAMIC_INDEX: return "invalid_dynamic_index";
    case QPACK_REASON_ENTRY_EVICTED: return "entry_evicted";
    case QPACK_REASON_REQUIRED_INSERT_COUNT_WRAP: return "ric_wrap_invalid";
    case QPACK_REASON_REQUIRED_INSERT_COUNT_TOO_SMALL: return "ric_too_small";
    case QPACK_REASON_RIC_MISMATCH: return "ric_mismatch";
    case QPACK_REASON_INVALID_BASE: return "invalid_base";
    case QPACK_REASON_NEGATIVE_BASE: return "negative_base";
    case QPACK_REASON_CAPACITY_EXCEEDED_LIMIT: return "capacity_exceeds_limit";
    case QPACK_REASON_ENTRY_LARGER_THAN_CAPACITY: return "entry_larger_than_capacity";
    case QPACK_REASON_TOO_MANY_BLOCKED_STREAMS: return "too_many_blocked_streams";
    case QPACK_REASON_DUPLICATE_PENDING_STREAM: return "duplicate_pending_stream";
    case QPACK_REASON_NO_PENDING_BLOCK: return "no_pending_block";
    case QPACK_REASON_MEMORY_LIMIT: return "memory_limit";
    case QPACK_REASON_FIELD_SECTION_TOO_LARGE: return "field_section_too_large";
    case QPACK_REASON_INVALID_INSTRUCTION: return "invalid_instruction";
    case QPACK_REASON_EMPTY_FIELD_NAME: return "empty_field_name";
    default: return "unknown";
    }
}

QpackStatus qpack_conn_feed_encoder(QpackConn *conn,
                                    const uint8_t *data,
                                    size_t len)
{
    if (conn == NULL || (data == NULL && len != 0)) {
        return QPACK_ERR_ARGUMENT;
    }
    if (conn->failed) {
        return (QpackStatus)conn->error.status;
    }
    return qpack_process_encoder_bytes(conn, data, len);
}

QpackStatus qpack_conn_feed_header(QpackConn *conn,
                                    uint64_t stream_id,
                                    const uint8_t *block,
                                    size_t len,
                                    QpackFieldSet *out)
{
    if (conn == NULL || block == NULL || out == NULL || len == 0) {
        return QPACK_ERR_ARGUMENT;
    }
    if (len > conn->config.max_block_bytes) {
        qpack_set_error(conn, QPACK_ERR_TOO_LARGE,
                        QPACK_REASON_FIELD_SECTION_TOO_LARGE,
                        stream_id, 0, 0, "header block exceeds max_block_bytes");
        return QPACK_ERR_TOO_LARGE;
    }
    return qpack_feed_header_internal(conn, stream_id, block, len, out);
}

QpackStatus qpack_conn_resume_header(QpackConn *conn,
                                     uint64_t stream_id,
                                     QpackFieldSet *out)
{
    if (conn == NULL || out == NULL) {
        return QPACK_ERR_ARGUMENT;
    }
    return qpack_resume_header_internal(conn, stream_id, out);
}

QpackStatus qpack_conn_cancel_stream(QpackConn *conn, uint64_t stream_id)
{
    if (conn == NULL) {
        return QPACK_ERR_ARGUMENT;
    }
    return qpack_cancel_stream_internal(conn, stream_id);
}

QpackStatus qpack_decode_block(QpackConn *conn,
                               uint64_t stream_id,
                               const uint8_t *block,
                               size_t len,
                               QpackFieldSet *out)
{
    if (conn == NULL || block == NULL || out == NULL || len == 0) {
        return QPACK_ERR_ARGUMENT;
    }
    if (len > conn->config.max_block_bytes) {
        qpack_set_error(conn, QPACK_ERR_TOO_LARGE,
                        QPACK_REASON_FIELD_SECTION_TOO_LARGE,
                        stream_id, 0, 0, "header block exceeds max_block_bytes");
        return QPACK_ERR_TOO_LARGE;
    }
    return qpack_decode_block_internal(conn, stream_id, block, len, out);
}
