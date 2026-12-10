#include "qpack_internal.h"

#include <string.h>

static QpackStatus fail_encoder(QpackConn *conn,
                               QpackReason reason,
                               size_t offset,
                               const char *message)
{
    qpack_set_error(conn, QPACK_ERR_ENCODER_STREAM, reason, 0, offset, 0,
                    message);
    return QPACK_ERR_ENCODER_STREAM;
}

static QpackStatus append_encoder_tail(QpackConn *conn,
                                       const uint8_t *data,
                                       size_t len)
{
    size_t needed = conn->encoder_tail_len + len;
    size_t new_cap;
    uint8_t *new_tail;

    if (needed > conn->config.max_block_bytes) {
        return fail_encoder(conn, QPACK_REASON_STRING_TOO_LONG,
                            conn->encoder_tail_len,
                            "encoder instruction exceeds buffered limit");
    }
    if (needed <= conn->encoder_tail_cap) {
        memcpy(conn->encoder_tail + conn->encoder_tail_len, data, len);
        conn->encoder_tail_len = needed;
        return QPACK_OK;
    }

    new_cap = conn->encoder_tail_cap == 0 ? needed : conn->encoder_tail_cap * 2;
    if (new_cap < needed) {
        new_cap = needed;
    }
    new_tail = qpack_realloc_accounted(conn, conn->encoder_tail,
                                      conn->encoder_tail_cap, new_cap);
    if (new_tail == NULL) {
        qpack_set_error(conn, QPACK_ERR_MEMORY, QPACK_REASON_MEMORY_LIMIT,
                        0, 0, 0, "encoder tail allocation failed");
        return QPACK_ERR_MEMORY;
    }
    conn->encoder_tail = new_tail;
    conn->encoder_tail_cap = new_cap;
    memcpy(conn->encoder_tail + conn->encoder_tail_len, data, len);
    conn->encoder_tail_len = needed;
    return QPACK_OK;
}

static QpackEntry *resolve_encoder_relative(QpackConn *conn, uint64_t index)
{
    uint64_t absolute;

    if (index >= conn->insert_count) {
        return NULL;
    }
    absolute = conn->insert_count - 1 - index;
    return qpack_table_resolve_absolute(conn, absolute);
}

static QpackStatus parse_insert_name_reference(QpackConn *conn,
                                              QpackCursor *cursor,
                                              uint8_t first)
{
    int static_reference = (first >> 6) & 1;
    uint64_t name_index;
    const uint8_t *name;
    size_t name_len;
    QpackStringView value_view;
    QpackBuffer huffman = {0};
    QpackStatus status;
    QpackEntry *dynamic_name = NULL;

    status = qpack_decode_prefix_first(cursor, first, 6, &name_index, NULL);
    if (status != QPACK_OK) {
        if (status == QPACK_ERR_TRUNCATED) {
            return QPACK_ERR_TRUNCATED;
        }
        return fail_encoder(conn, QPACK_REASON_TRUNCATED, cursor->pos,
                            "truncated insert name index");
    }

    if (static_reference) {
        if (name_index >= qpack_static_count) {
            return fail_encoder(conn, QPACK_REASON_INVALID_STATIC_INDEX,
                                cursor->pos, "invalid static name index");
        }
        name = qpack_static_table[name_index].name;
        name_len = qpack_static_table[name_index].name_len;
    } else {
        dynamic_name = resolve_encoder_relative(conn, name_index);
        if (dynamic_name == NULL) {
            return fail_encoder(conn, QPACK_REASON_INVALID_DYNAMIC_INDEX,
                                cursor->pos, "invalid dynamic name index");
        }
        name = (const uint8_t *)dynamic_name->name;
        name_len = dynamic_name->name_len;
    }

    status = qpack_read_string(conn, cursor, 0, 0, 7, 7, &huffman,
                               &value_view);
    if (status != QPACK_OK) {
        qpack_free_accounted(conn, huffman.data, huffman.cap);
        if (status == QPACK_ERR_TRUNCATED) {
            return QPACK_ERR_TRUNCATED;
        }
        return fail_encoder(conn, (QpackReason)conn->error.reason,
                            cursor->pos, "invalid encoder value string");
    }

    status = qpack_table_add(conn, name, name_len,
                             value_view.data, value_view.len);
    qpack_free_accounted(conn, huffman.data, huffman.cap);
    return status;
}

static QpackStatus parse_insert_literal_name(QpackConn *conn,
                                            QpackCursor *cursor,
                                            uint8_t first)
{
    QpackStringView name_view;
    QpackStringView value_view;
    QpackBuffer huffman = {0};
    QpackStatus status;

    status = qpack_read_string(conn, cursor, first, 1, 5, 5, &huffman,
                               &name_view);
    if (status != QPACK_OK) {
        qpack_free_accounted(conn, huffman.data, huffman.cap);
        if (status == QPACK_ERR_TRUNCATED) {
            return QPACK_ERR_TRUNCATED;
        }
        return fail_encoder(conn, (QpackReason)conn->error.reason,
                            cursor->pos, "invalid encoder name string");
    }

    status = qpack_read_string(conn, cursor, 0, 0, 7, 7, &huffman,
                               &value_view);
    if (status != QPACK_OK) {
        qpack_free_accounted(conn, huffman.data, huffman.cap);
        if (status == QPACK_ERR_TRUNCATED) {
            return QPACK_ERR_TRUNCATED;
        }
        return fail_encoder(conn, (QpackReason)conn->error.reason,
                            cursor->pos, "invalid encoder value string");
    }

    status = qpack_table_add(conn, name_view.data, name_view.len,
                             value_view.data, value_view.len);
    qpack_free_accounted(conn, huffman.data, huffman.cap);
    return status;
}

static QpackStatus parse_duplicate(QpackConn *conn,
                                   QpackCursor *cursor,
                                   uint8_t first)
{
    uint64_t index;
    QpackEntry *source;
    QpackStatus status = qpack_decode_prefix_first(cursor, first, 5, &index,
                                                   NULL);
    if (status != QPACK_OK) {
        if (status == QPACK_ERR_TRUNCATED) {
            return QPACK_ERR_TRUNCATED;
        }
        return fail_encoder(conn, QPACK_REASON_TRUNCATED, cursor->pos,
                            "truncated duplicate index");
    }

    source = resolve_encoder_relative(conn, index);
    if (source == NULL) {
        return fail_encoder(conn, QPACK_REASON_ENTRY_EVICTED, cursor->pos,
                            "duplicate references missing dynamic entry");
    }

    return qpack_table_add(conn, (const uint8_t *)source->name,
                           source->name_len,
                           (const uint8_t *)source->value,
                           source->value_len);
}

static QpackStatus parse_encoder_instruction(QpackConn *conn,
                                             QpackCursor *cursor)
{
    uint8_t first;
    QpackStatus status = qpack_cursor_u8(cursor, &first);
    if (status != QPACK_OK) {
        return QPACK_ERR_TRUNCATED;
    }

    if ((first & 0x80) != 0) {
        return parse_insert_name_reference(conn, cursor, first);
    }
    if ((first & 0xe0) == 0x20) {
        uint64_t capacity;
        status = qpack_decode_prefix_first(cursor, first, 5, &capacity, NULL);
        if (status != QPACK_OK) {
            if (status == QPACK_ERR_TRUNCATED) {
                return QPACK_ERR_TRUNCATED;
            }
            return fail_encoder(conn, QPACK_REASON_TRUNCATED, cursor->pos,
                                "truncated table capacity");
        }
        if (capacity > conn->config.max_table_capacity) {
            return fail_encoder(conn, QPACK_REASON_CAPACITY_EXCEEDED_LIMIT,
                                cursor->pos, "capacity exceeds decoder limit");
        }
        return qpack_table_set_capacity(conn, (uint32_t)capacity);
    }
    if ((first & 0xe0) == 0x00) {
        return parse_duplicate(conn, cursor, first);
    }
    if ((first & 0xc0) == 0x40) {
        return parse_insert_literal_name(conn, cursor, first);
    }

    return fail_encoder(conn, QPACK_REASON_INVALID_INSTRUCTION, cursor->pos,
                        "unknown encoder instruction");
}

static QpackStatus process_sequence(QpackConn *conn,
                                    const uint8_t *data,
                                    size_t len,
                                    int is_tail_buffer)
{
    QpackCursor cursor = {data, len, 0};

    while (cursor.pos < cursor.len) {
        size_t instruction_start = cursor.pos;
        QpackStatus status = parse_encoder_instruction(conn, &cursor);
        if (status == QPACK_ERR_TRUNCATED) {
            size_t remaining = cursor.len - instruction_start;
            if (is_tail_buffer) {
                memmove(conn->encoder_tail,
                        conn->encoder_tail + instruction_start, remaining);
                conn->encoder_tail_len = remaining;
            } else {
                uint8_t *tail = qpack_alloc(conn, remaining == 0 ? 1 : remaining);
                if (tail == NULL) {
                    qpack_set_error(conn, QPACK_ERR_MEMORY,
                                    QPACK_REASON_MEMORY_LIMIT, 0, 0, 0,
                                    "encoder tail allocation failed");
                    return QPACK_ERR_MEMORY;
                }
                memcpy(tail, data + instruction_start, remaining);
                qpack_free_accounted(conn, conn->encoder_tail,
                                     conn->encoder_tail_cap);
                conn->encoder_tail = tail;
                conn->encoder_tail_cap = remaining;
                conn->encoder_tail_len = remaining;
            }
            conn->error.status = QPACK_OK;
            conn->error.reason = QPACK_REASON_NONE;
            conn->error.message[0] = '\0';
            return QPACK_OK;
        }
        if (status != QPACK_OK) {
            return status;
        }
    }

    if (is_tail_buffer) {
        conn->encoder_tail_len = 0;
    }
    return QPACK_OK;
}

QpackStatus qpack_process_encoder_bytes(QpackConn *conn,
                                        const uint8_t *data,
                                        size_t len)
{
    QpackStatus status;

    if (conn->encoder_tail_len != 0) {
        status = append_encoder_tail(conn, data, len);
        if (status != QPACK_OK) {
            return status;
        }
        return process_sequence(conn, conn->encoder_tail,
                                conn->encoder_tail_len, 1);
    }
    return process_sequence(conn, data, len, 0);
}
