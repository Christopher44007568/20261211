#include "qpack_internal.h"

#include <limits.h>
#include <string.h>

#define QPACK_MAX_INTEGER ((uint64_t)((1ULL << 62) - 1))

QpackStatus qpack_cursor_u8(QpackCursor *cursor, uint8_t *value)
{
    if (cursor == NULL || value == NULL || cursor->pos >= cursor->len) {
        return QPACK_ERR_TRUNCATED;
    }
    *value = cursor->data[cursor->pos++];
    return QPACK_OK;
}

QpackStatus qpack_decode_prefix_first(QpackCursor *cursor,
                                     uint8_t first,
                                     unsigned prefix_bits,
                                     uint64_t *value,
                                     QpackReason *reason)
{
    uint64_t prefix_max;
    uint64_t decoded;
    unsigned shift = 0;

    if (prefix_bits == 0 || prefix_bits > 8 || value == NULL) {
        if (reason != NULL) {
            *reason = QPACK_REASON_INTEGER_OVERFLOW;
        }
        return QPACK_ERR_INTEGER;
    }

    prefix_max = (1ULL << prefix_bits) - 1;
    decoded = first & prefix_max;
    if (decoded < prefix_max) {
        *value = decoded;
        return QPACK_OK;
    }

    for (;;) {
        uint8_t byte;
        uint64_t payload;
        QpackStatus status = qpack_cursor_u8(cursor, &byte);
        if (status != QPACK_OK) {
            if (reason != NULL) {
                *reason = QPACK_REASON_TRUNCATED;
            }
            return status;
        }

        payload = byte & 0x7f;
        if (shift >= 64 || payload > (UINT64_MAX >> shift)) {
            if (reason != NULL) {
                *reason = QPACK_REASON_INTEGER_OVERFLOW;
            }
            return QPACK_ERR_INTEGER;
        }
        decoded += payload << shift;
        if (decoded > QPACK_MAX_INTEGER) {
            if (reason != NULL) {
                *reason = QPACK_REASON_INTEGER_OVERFLOW;
            }
            return QPACK_ERR_INTEGER;
        }
        if ((byte & 0x80) == 0) {
            break;
        }
        shift += 7;
        if (shift > 63) {
            if (reason != NULL) {
                *reason = QPACK_REASON_INTEGER_OVERFLOW;
            }
            return QPACK_ERR_INTEGER;
        }
    }

    *value = decoded;
    return QPACK_OK;
}

QpackStatus qpack_read_prefix(QpackCursor *cursor,
                              unsigned prefix_bits,
                              uint64_t *value,
                              QpackReason *reason)
{
    uint8_t first;
    QpackStatus status = qpack_cursor_u8(cursor, &first);
    if (status != QPACK_OK) {
        if (reason != NULL) {
            *reason = QPACK_REASON_TRUNCATED;
        }
        return status;
    }
    return qpack_decode_prefix_first(cursor, first, prefix_bits, value, reason);
}

QpackStatus qpack_read_string(QpackConn *conn,
                              QpackCursor *cursor,
                              uint8_t first_byte,
                              int has_first_byte,
                              unsigned length_prefix_bits,
                              unsigned huffman_shift,
                              QpackBuffer *huffman_storage,
                              QpackStringView *result)
{
    uint8_t header;
    uint8_t huffman_flag;
    uint64_t encoded_length;
    size_t length;
    const uint8_t *raw;
    QpackReason reason = QPACK_REASON_NONE;
    QpackStatus status;

    if (conn == NULL || cursor == NULL || result == NULL ||
        length_prefix_bits < 1 || length_prefix_bits > 7 ||
        huffman_shift > 7) {
        return QPACK_ERR_ARGUMENT;
    }

    if (has_first_byte) {
        header = first_byte;
    } else {
        status = qpack_cursor_u8(cursor, &header);
        if (status != QPACK_OK) {
            qpack_set_error(conn, status, QPACK_REASON_TRUNCATED, 0,
                            cursor->pos, 0, "truncated string header");
            return status;
        }
    }

    huffman_flag = (uint8_t)((header >> huffman_shift) & 1u);
    status = qpack_decode_prefix_first(cursor, header, length_prefix_bits,
                                       &encoded_length, &reason);
    if (status != QPACK_OK) {
        qpack_set_error(conn, status, reason, 0, cursor->pos, 0,
                        "invalid string length integer");
        return status;
    }

    if (encoded_length > (uint64_t)conn->config.max_block_bytes) {
        qpack_set_error(conn, QPACK_ERR_TOO_LARGE,
                        QPACK_REASON_STRING_TOO_LONG, 0, cursor->pos, 0,
                        "string length exceeds implementation limit");
        return QPACK_ERR_TOO_LARGE;
    }
    length = (size_t)encoded_length;
    if (length > cursor->len - cursor->pos) {
        qpack_set_error(conn, QPACK_ERR_TRUNCATED,
                        QPACK_REASON_TRUNCATED, 0, cursor->pos, 0,
                        "truncated string data");
        return QPACK_ERR_TRUNCATED;
    }

    raw = cursor->data + cursor->pos;
    cursor->pos += length;
    result->data = raw;
    result->len = length;
    result->huffman = huffman_flag;

    if (!huffman_flag) {
        return QPACK_OK;
    }

    if (huffman_storage == NULL) {
        qpack_set_error(conn, QPACK_ERR_ARGUMENT, QPACK_REASON_HUFFMAN,
                        0, cursor->pos, 0, "missing Huffman storage");
        return QPACK_ERR_ARGUMENT;
    }

    /* Every Huffman symbol has at least five encoded bits. */
    if (qpack_buffer_reserve(conn, huffman_storage,
                              huffman_storage->len + length * 2 + 8) != 0) {
        qpack_set_error(conn, QPACK_ERR_MEMORY, QPACK_REASON_MEMORY_LIMIT,
                        0, cursor->pos, 0, "Huffman output allocation failed");
        return QPACK_ERR_MEMORY;
    }

    size_t produced = 0;
    uint8_t *destination = huffman_storage->data + huffman_storage->len;
    size_t capacity = huffman_storage->cap - huffman_storage->len;
    status = qpack_huffman_decode(raw, length, destination, capacity,
                                  &produced, &reason);
    if (status != QPACK_OK) {
        qpack_set_error(conn, status, reason, 0, cursor->pos, 0,
                        "invalid Huffman string");
        return status;
    }

    huffman_storage->len += produced;
    result->data = destination;
    result->len = produced;
    return QPACK_OK;
}

void qpack_free_entry(QpackConn *conn, QpackEntry *entry)
{
    if (entry == NULL) {
        return;
    }
    qpack_free_accounted(conn, entry->name, entry->name_len + 1);
    qpack_free_accounted(conn, entry->value, entry->value_len + 1);
}
