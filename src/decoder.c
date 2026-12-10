#include "qpack_internal.h"

#include <string.h>

static QpackStatus fail_field(QpackConn *conn,
                              QpackReason reason,
                              uint64_t stream_id,
                              size_t offset,
                              uint64_t required,
                              const char *message)
{
    qpack_set_error(conn, QPACK_ERR_DECOMPRESSION, reason, stream_id,
                    offset, required, message);
    return QPACK_ERR_DECOMPRESSION;
}

void qpack_stage_reset(QpackConn *conn)
{
    size_t i;
    for (i = 0; i < conn->stage_owned_count; i++) {
        qpack_free_accounted(conn, conn->stage_owned[i].data,
                             conn->stage_owned[i].size);
    }
    conn->stage_owned_count = 0;
    conn->stage_count = 0;

    QpackStageBlock *first = conn->stage_arena;
    if (first == NULL) {
        conn->stage_arena_tail = NULL;
        return;
    }
    first->length = 0;
    QpackStageBlock *block = first->next;
    while (block != NULL) {
        QpackStageBlock *next = block->next;
        qpack_free_accounted(conn, block->data, block->capacity);
        qpack_free_accounted(conn, block, sizeof(*block));
        block = next;
    }
    first->next = NULL;
    conn->stage_arena_tail = first;
}

static uint8_t *stage_arena_copy(QpackConn *conn,
                               const uint8_t *source,
                               size_t length)
{
    QpackStageBlock *tail = conn->stage_arena_tail;

    if (tail == NULL || tail->capacity - tail->length < length) {
        size_t capacity = 256;
        if (capacity < length) {
            capacity = length;
        }
        QpackStageBlock *block = qpack_alloc(conn, sizeof(*block));
        uint8_t *data = qpack_alloc(conn, capacity);
        if (block == NULL || data == NULL) {
            if (block != NULL) {
                qpack_free_accounted(conn, block, sizeof(*block));
            }
            if (data != NULL) {
                qpack_free_accounted(conn, data, capacity);
            }
            return NULL;
        }
        block->data = data;
        block->capacity = capacity;
        block->length = 0;
        block->next = NULL;
        if (conn->stage_arena == NULL) {
            conn->stage_arena = block;
        } else {
            conn->stage_arena_tail->next = block;
        }
        conn->stage_arena_tail = block;
        tail = block;
    }

    uint8_t *destination = tail->data + tail->length;
    if (length != 0) {
        memcpy(destination, source, length);
    }
    tail->length += length;
    return destination;
}

static QpackStatus retain_owned_string(QpackConn *conn,
                                     uint8_t *data,
                                     size_t size)
{
    if (conn->stage_owned_count == conn->stage_owned_cap) {
        size_t new_cap = conn->stage_owned_cap * 2;
        QpackOwnedString *new_owned = qpack_realloc_accounted(
            conn, conn->stage_owned,
            conn->stage_owned_cap * sizeof(QpackOwnedString),
            new_cap * sizeof(QpackOwnedString));
        if (new_owned == NULL) {
            return QPACK_ERR_MEMORY;
        }
        conn->stage_owned = new_owned;
        conn->stage_owned_cap = new_cap;
    }
    conn->stage_owned[conn->stage_owned_count].data = data;
    conn->stage_owned[conn->stage_owned_count].size = size;
    conn->stage_owned_count++;
    return QPACK_OK;
}

static QpackStatus read_field_string(QpackConn *conn,
                                    QpackCursor *cursor,
                                    uint8_t first_byte,
                                    int has_first_byte,
                                    unsigned length_prefix_bits,
                                    unsigned huffman_shift,
                                    QpackStringView *result)
{
    QpackBuffer temporary = {0};
    QpackStatus status = qpack_read_string(
        conn, cursor, first_byte, has_first_byte,
        length_prefix_bits, huffman_shift, &temporary, result);

    if (status != QPACK_OK) {
        qpack_free_accounted(conn, temporary.data, temporary.cap);
        return status;
    }

    if (!result->huffman) {
        qpack_free_accounted(conn, temporary.data, temporary.cap);
        return QPACK_OK;
    }

    size_t allocation_size = result->len == 0 ? 1 : result->len;
    uint8_t *owned = qpack_alloc(conn, allocation_size);
    if (owned == NULL) {
        qpack_free_accounted(conn, temporary.data, temporary.cap);
        qpack_set_error(conn, QPACK_ERR_MEMORY, QPACK_REASON_MEMORY_LIMIT,
                        0, cursor->pos, 0, "decoded string allocation failed");
        return QPACK_ERR_MEMORY;
    }
    memcpy(owned, result->data, result->len);

    status = retain_owned_string(conn, owned, allocation_size);
    if (status != QPACK_OK) {
        qpack_free_accounted(conn, owned, allocation_size);
        qpack_free_accounted(conn, temporary.data, temporary.cap);
        return status;
    }

    result->data = owned;
    qpack_free_accounted(conn, temporary.data, temporary.cap);
    return QPACK_OK;
}

static QpackStatus add_field(QpackConn *conn,
                           const uint8_t *name,
                           size_t name_len,
                           const uint8_t *value,
                           size_t value_len,
                           uint8_t flags,
                           size_t *section_size)
{
    if (name_len == 0) {
        return QPACK_ERR_PROTOCOL;
    }
    uint64_t field_size = (uint64_t)name_len + value_len + 32;
    if (*section_size + field_size > conn->config.max_field_section_bytes) {
        return QPACK_ERR_TOO_LARGE;
    }

    uint8_t *stored_name = stage_arena_copy(conn, name, name_len);
    uint8_t *stored_value = stage_arena_copy(conn, value, value_len);
    if (stored_name == NULL || stored_value == NULL) {
        return QPACK_ERR_MEMORY;
    }

    if (conn->stage_count == conn->stage_cap) {
        size_t new_cap = conn->stage_cap * 2;
        QpackField *new_fields = qpack_realloc_accounted(
            conn, conn->stage_fields,
            conn->stage_cap * sizeof(QpackField),
            new_cap * sizeof(QpackField));
        if (new_fields == NULL) {
            return QPACK_ERR_MEMORY;
        }
        conn->stage_fields = new_fields;
        conn->stage_cap = new_cap;
    }

    QpackField *field = &conn->stage_fields[conn->stage_count++];
    field->name = stored_name;
    field->name_len = name_len;
    field->value = stored_value;
    field->value_len = value_len;
    field->flags = flags;
    *section_size += (size_t)field_size;
    return QPACK_OK;
}

static QpackStatus read_required_insert_count(QpackConn *conn,
                                             QpackCursor *cursor,
                                             uint64_t *required)
{
    uint64_t encoded;
    uint32_t max_entries = conn->config.max_table_capacity / 32;
    uint64_t full_range;
    uint64_t max_value;
    uint64_t max_wrapped;
    uint64_t reconstructed;
    QpackReason reason = QPACK_REASON_NONE;
    QpackStatus status = qpack_read_prefix(cursor, 8, &encoded, &reason);
    if (status != QPACK_OK) {
        return fail_field(conn, QPACK_REASON_TRUNCATED, 0, cursor->pos, 0,
                          "truncated Required Insert Count");
    }

    if (encoded == 0) {
        *required = 0;
        return QPACK_OK;
    }
    if (max_entries == 0) {
        return fail_field(conn, QPACK_REASON_REQUIRED_INSERT_COUNT_WRAP,
                          0, cursor->pos, encoded,
                          "non-zero RIC with zero table capacity");
    }

    full_range = 2ULL * max_entries;
    if (encoded > full_range) {
        return fail_field(conn, QPACK_REASON_REQUIRED_INSERT_COUNT_WRAP,
                          0, cursor->pos, encoded,
                          "encoded Required Insert Count out of range");
    }

    max_value = conn->insert_count + max_entries;
    max_wrapped = (max_value / full_range) * full_range;
    reconstructed = max_wrapped + encoded - 1;
    if (reconstructed > max_value) {
        if (reconstructed <= full_range) {
            return fail_field(conn, QPACK_REASON_REQUIRED_INSERT_COUNT_WRAP,
                              0, cursor->pos, reconstructed,
                              "invalid RIC wrapping");
        }
        reconstructed -= full_range;
    }
    if (reconstructed == 0) {
        return fail_field(conn, QPACK_REASON_REQUIRED_INSERT_COUNT_WRAP,
                          0, cursor->pos, reconstructed,
                          "zero Required Insert Count encoding");
    }

    *required = reconstructed;
    return QPACK_OK;
}

static QpackStatus read_base(QpackConn *conn,
                             QpackCursor *cursor,
                             uint64_t required,
                             uint64_t *base)
{
    uint8_t first;
    uint64_t delta;
    int sign;
    QpackReason reason = QPACK_REASON_NONE;
    QpackStatus status = qpack_cursor_u8(cursor, &first);
    if (status != QPACK_OK) {
        return fail_field(conn, QPACK_REASON_TRUNCATED, 0, cursor->pos,
                          required, "truncated Base prefix");
    }

    sign = (first >> 7) & 1;
    status = qpack_decode_prefix_first(cursor, first, 7, &delta, &reason);
    if (status != QPACK_OK) {
        return fail_field(conn, QPACK_REASON_TRUNCATED, 0, cursor->pos,
                          required, "truncated Delta Base");
    }

    if (sign == 0) {
        if (required > UINT64_MAX - delta) {
            return fail_field(conn, QPACK_REASON_INVALID_BASE, 0, cursor->pos,
                              required, "Base overflow");
        }
        *base = required + delta;
    } else {
        if (required <= delta) {
            return fail_field(conn, QPACK_REASON_NEGATIVE_BASE, 0,
                              cursor->pos, required, "negative Base");
        }
        *base = required - delta - 1;
    }
    return QPACK_OK;
}

static QpackStatus resolve_dynamic_reference(QpackConn *conn,
                                           uint64_t base,
                                           uint64_t index,
                                           uint64_t required,
                                           int post_base,
                                           QpackEntry **entry,
                                           uint64_t *largest_referenced)
{
    uint64_t absolute;
    QpackReason reason;

    if (post_base) {
        if (__builtin_add_overflow(base, index, &absolute)) {
            reason = QPACK_REASON_INVALID_DYNAMIC_INDEX;
            return fail_field(conn, reason, 0, 0, required,
                              "post-base index overflow");
        }
    } else {
        if (base == 0 || index >= base) {
            reason = QPACK_REASON_INVALID_DYNAMIC_INDEX;
            return fail_field(conn, reason, 0, 0, required,
                              "relative dynamic index precedes Base");
        }
        absolute = base - 1 - index;
    }

    if (absolute >= required) {
        return fail_field(conn,
                           QPACK_REASON_REQUIRED_INSERT_COUNT_TOO_SMALL,
                           0, 0, required,
                           "dynamic reference beyond Required Insert Count");
    }

    *entry = qpack_table_resolve_absolute(conn, absolute);
    if (*entry == NULL) {
        if (absolute < conn->dropped_count) {
            reason = QPACK_REASON_ENTRY_EVICTED;
        } else {
            reason = QPACK_REASON_INVALID_DYNAMIC_INDEX;
        }
        return fail_field(conn, reason, 0, 0, required,
                          "dynamic table entry is unavailable");
    }
    if (largest_referenced != NULL && absolute > *largest_referenced) {
        *largest_referenced = absolute;
    }
    return QPACK_OK;
}

static QpackStatus queue_section_ack(QpackConn *conn, uint64_t stream_id)
{
    QpackBuffer control = {0};
    QpackStatus status = qpack_append_prefixed_integer(
        conn, &control, 0x80, 7, stream_id);
    if (status == QPACK_OK) {
        if (qpack_append_decoder_bytes(conn, control.data, control.len) != 0) {
            status = QPACK_ERR_MEMORY;
        }
    }
    qpack_free_accounted(conn, control.data, control.cap);
    return status;
}

QpackStatus qpack_decode_block_internal(QpackConn *conn,
                                        uint64_t stream_id,
                                        const uint8_t *block,
                                        size_t len,
                                        QpackFieldSet *out)
{
    QpackCursor cursor = {block, len, 0};
    uint64_t required = 0;
    uint64_t base = 0;
    size_t section_size = 0;
    uint64_t largest_dynamic_abs = 0;
    int dynamic_reference_seen = 0;
    QpackStatus status;

    qpack_stage_reset(conn);

    status = read_required_insert_count(conn, &cursor, &required);
    if (status != QPACK_OK) {
        return status;
    }

    if (required > conn->insert_count) {
        qpack_set_error(conn, QPACK_BLOCKED, QPACK_REASON_NONE, stream_id,
                        cursor.pos, required,
                        "field section waits for dynamic table entries");
        return QPACK_BLOCKED;
    }

    status = read_base(conn, &cursor, required, &base);
    if (status != QPACK_OK) {
        return status;
    }

    while (cursor.pos < cursor.len) {
        uint8_t first;
        uint64_t index = 0;
        uint8_t never_indexed = 0;
        const uint8_t *name;
        size_t name_len;
        const uint8_t *value;
        size_t value_len;
        QpackEntry *dynamic_entry = NULL;
        const QpackStaticEntry *static_entry = NULL;
        QpackStringView string_view;

        status = qpack_cursor_u8(&cursor, &first);
        if (status != QPACK_OK) {
            return fail_field(conn, QPACK_REASON_TRUNCATED, stream_id,
                              cursor.pos, required, "truncated representation");
        }

        if ((first & 0x80) != 0) {
            int static_reference = (first >> 6) & 1;
            status = qpack_decode_prefix_first(&cursor, first, 6, &index, NULL);
            if (status != QPACK_OK) {
                return fail_field(conn, QPACK_REASON_TRUNCATED, stream_id,
                                  cursor.pos, required,
                                  "truncated indexed field index");
            }

            if (static_reference) {
                if (index >= qpack_static_count) {
                    return fail_field(conn, QPACK_REASON_INVALID_STATIC_INDEX,
                                      stream_id, cursor.pos, required,
                                      "invalid static table index");
                }
                static_entry = &qpack_static_table[index];
                name = static_entry->name;
                name_len = static_entry->name_len;
                value = static_entry->value;
                value_len = static_entry->value_len;
            } else {
                status = resolve_dynamic_reference(conn, base, index, required,
                                                    0, &dynamic_entry, &largest_dynamic_abs);
                dynamic_reference_seen = 1;
                if (status != QPACK_OK) {
                    return status;
                }
                name = (const uint8_t *)dynamic_entry->name;
                name_len = dynamic_entry->name_len;
                value = (const uint8_t *)dynamic_entry->value;
                value_len = dynamic_entry->value_len;
            }
        } else if ((first & 0xf0) == 0x10) {
            status = qpack_decode_prefix_first(&cursor, first, 4, &index, NULL);
            if (status != QPACK_OK) {
                return fail_field(conn, QPACK_REASON_TRUNCATED, stream_id,
                                  cursor.pos, required,
                                  "truncated post-base index");
            }
            status = resolve_dynamic_reference(conn, base, index, required,
                                               1, &dynamic_entry, &largest_dynamic_abs);
            dynamic_reference_seen = 1;
            if (status != QPACK_OK) {
                return status;
            }
            name = (const uint8_t *)dynamic_entry->name;
            name_len = dynamic_entry->name_len;
            value = (const uint8_t *)dynamic_entry->value;
            value_len = dynamic_entry->value_len;
        } else if ((first & 0xe0) == 0x20) {
            never_indexed = (uint8_t)((first >> 4) & 1);
            status = read_field_string(conn, &cursor, first, 1, 3, 3,
                                       &string_view);
            if (status != QPACK_OK) {
                return fail_field(conn,
                                  conn->error.reason == QPACK_REASON_NONE ?
                                      QPACK_REASON_TRUNCATED :
                                      (QpackReason)conn->error.reason,
                                  stream_id, cursor.pos, required,
                                  "invalid literal field name");
            }
            name = string_view.data;
            name_len = string_view.len;

            status = read_field_string(conn, &cursor, 0, 0, 7, 7,
                                       &string_view);
            if (status != QPACK_OK) {
                return fail_field(conn,
                                  conn->error.reason == QPACK_REASON_NONE ?
                                      QPACK_REASON_TRUNCATED :
                                      (QpackReason)conn->error.reason,
                                  stream_id, cursor.pos, required,
                                  "invalid literal field value");
            }
            value = string_view.data;
            value_len = string_view.len;
        } else if ((first & 0xc0) == 0x40) {
            int static_reference = (first >> 4) & 1;
            never_indexed = (uint8_t)((first >> 5) & 1);
            status = qpack_decode_prefix_first(&cursor, first, 4, &index, NULL);
            if (status != QPACK_OK) {
                return fail_field(conn, QPACK_REASON_TRUNCATED, stream_id,
                                  cursor.pos, required,
                                  "truncated name reference index");
            }

            if (static_reference) {
                if (index >= qpack_static_count) {
                    return fail_field(conn, QPACK_REASON_INVALID_STATIC_INDEX,
                                      stream_id, cursor.pos, required,
                                      "invalid static name index");
                }
                name = qpack_static_table[index].name;
                name_len = qpack_static_table[index].name_len;
            } else {
                status = resolve_dynamic_reference(conn, base, index, required,
                                                  0, &dynamic_entry, &largest_dynamic_abs);
                dynamic_reference_seen = 1;
                if (status != QPACK_OK) {
                    return status;
                }
                name = (const uint8_t *)dynamic_entry->name;
                name_len = dynamic_entry->name_len;
            }

            status = read_field_string(conn, &cursor, 0, 0, 7, 7,
                                       &string_view);
            if (status != QPACK_OK) {
                return fail_field(conn,
                                  conn->error.reason == QPACK_REASON_NONE ?
                                      QPACK_REASON_TRUNCATED :
                                      (QpackReason)conn->error.reason,
                                  stream_id, cursor.pos, required,
                                  "invalid literal field value");
            }
            value = string_view.data;
            value_len = string_view.len;
        } else if ((first & 0xf0) == 0x00) {
            never_indexed = (uint8_t)((first >> 4) & 1);
            status = qpack_decode_prefix_first(&cursor, first, 3, &index, NULL);
            if (status != QPACK_OK) {
                return fail_field(conn, QPACK_REASON_TRUNCATED, stream_id,
                                  cursor.pos, required,
                                  "truncated post-base name index");
            }
            status = resolve_dynamic_reference(conn, base, index, required,
                                               1, &dynamic_entry, &largest_dynamic_abs);
            dynamic_reference_seen = 1;
            if (status != QPACK_OK) {
                return status;
            }
            name = (const uint8_t *)dynamic_entry->name;
            name_len = dynamic_entry->name_len;

            status = read_field_string(conn, &cursor, 0, 0, 7, 7,
                                       &string_view);
            if (status != QPACK_OK) {
                return fail_field(conn,
                                  conn->error.reason == QPACK_REASON_NONE ?
                                      QPACK_REASON_TRUNCATED :
                                      (QpackReason)conn->error.reason,
                                  stream_id, cursor.pos, required,
                                  "invalid post-base literal value");
            }
            value = string_view.data;
            value_len = string_view.len;
        } else {
            return fail_field(conn, QPACK_REASON_INVALID_INSTRUCTION,
                              stream_id, cursor.pos, required,
                              "unknown field representation");
        }

        status = add_field(conn, name, name_len, value, value_len,
                           never_indexed, &section_size);
        if (status == QPACK_ERR_PROTOCOL) {
            return fail_field(conn, QPACK_REASON_EMPTY_FIELD_NAME,
                              stream_id, cursor.pos, required,
                              "header field name must not be empty");
        }
        if (status == QPACK_ERR_TOO_LARGE) {
            return fail_field(conn, QPACK_REASON_FIELD_SECTION_TOO_LARGE,
                              stream_id, cursor.pos, required,
                              "decoded field section exceeds limit");
        }
        if (status != QPACK_OK) {
            return fail_field(conn, QPACK_REASON_MEMORY_LIMIT,
                              stream_id, cursor.pos, required,
                              "field staging allocation failed");
        }
    }

    uint64_t expected_required =
        dynamic_reference_seen ? largest_dynamic_abs + 1 : 0;
    if (required != expected_required) {
        QpackReason ric_reason = required < expected_required
            ? QPACK_REASON_REQUIRED_INSERT_COUNT_TOO_SMALL
            : QPACK_REASON_RIC_MISMATCH;
        return fail_field(conn, ric_reason, stream_id, cursor.pos, required,
                          "Required Insert Count does not match references");
    }

    if (required != 0) {
        status = queue_section_ack(conn, stream_id);
        if (status != QPACK_OK) {
            return fail_field(conn, QPACK_REASON_MEMORY_LIMIT, stream_id,
                              cursor.pos, required,
                              "decoder control output allocation failed");
        }
    }

    conn->error.status = QPACK_OK;
    conn->error.reason = QPACK_REASON_NONE;
    conn->error.stream_id = 0;
    conn->error.offset = 0;
    conn->error.required_insert_count = 0;
    conn->error.message[0] = '\0';

    out->fields = conn->stage_fields;
    out->count = conn->stage_count;
    return QPACK_OK;
}
