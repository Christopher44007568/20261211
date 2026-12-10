#include "qpack_internal.h"

#include <string.h>

QpackEntry *qpack_table_resolve_absolute(const QpackConn *conn,
                                        uint64_t absolute_index)
{
    uint64_t position;
    size_t slot;

    if (conn == NULL || absolute_index < conn->dropped_count ||
        absolute_index >= conn->insert_count) {
        return NULL;
    }

    position = absolute_index - conn->dropped_count;
    if (position >= (uint64_t)conn->table_count) {
        return NULL;
    }
    slot = (conn->table_head + (size_t)position) % conn->table_slot_cap;
    return &conn->table_slots[slot];
}

static QpackStatus evict_oldest(QpackConn *conn)
{
    QpackEntry *oldest;
    size_t slot;

    if (conn->table_count == 0) {
        return QPACK_OK;
    }
    slot = conn->table_head;
    oldest = &conn->table_slots[slot];
    conn->table_size -= oldest->entry_size;
    qpack_free_entry(conn, oldest);
    memset(oldest, 0, sizeof(*oldest));

    conn->table_head = (conn->table_head + 1) % conn->table_slot_cap;
    conn->table_count--;
    conn->dropped_count++;
    return QPACK_OK;
}

QpackStatus qpack_table_set_capacity(QpackConn *conn, uint32_t capacity)
{
    if (capacity > conn->config.max_table_capacity) {
        qpack_set_error(conn, QPACK_ERR_ENCODER_STREAM,
                        QPACK_REASON_CAPACITY_EXCEEDED_LIMIT, 0, 0, 0,
                        "dynamic table capacity exceeds decoder limit");
        return QPACK_ERR_ENCODER_STREAM;
    }

    conn->table_capacity = capacity;
    while (conn->table_size > capacity) {
        QpackStatus status = evict_oldest(conn);
        if (status != QPACK_OK) {
            return status;
        }
    }
    return QPACK_OK;
}

QpackStatus qpack_table_add(QpackConn *conn,
                           const uint8_t *name,
                           size_t name_len,
                           const uint8_t *value,
                           size_t value_len)
{
    uint32_t entry_size = (uint32_t)(name_len + value_len + 32);
    char *name_copy;
    char *value_copy;
    QpackEntry *slot;
    size_t slot_index;

    if (name == NULL || value == NULL || name_len > UINT32_MAX ||
        value_len > UINT32_MAX) {
        return QPACK_ERR_ARGUMENT;
    }
    if (name_len == 0) {
        qpack_set_error(conn, QPACK_ERR_ENCODER_STREAM,
                        QPACK_REASON_EMPTY_FIELD_NAME, 0, 0, 0,
                        "dynamic table entry name must not be empty");
        return QPACK_ERR_ENCODER_STREAM;
    }
    if (entry_size > conn->table_capacity) {
        qpack_set_error(conn, QPACK_ERR_ENCODER_STREAM,
                        QPACK_REASON_ENTRY_LARGER_THAN_CAPACITY, 0, 0, 0,
                        "dynamic table entry is larger than capacity");
        return QPACK_ERR_ENCODER_STREAM;
    }

    /*
     * Copy before eviction because an insert with a dynamic name reference or
     * a duplicate can reference an entry that this insertion evicts.
     */
    name_copy = qpack_alloc(conn, name_len + 1);
    if (name_copy == NULL) {
        qpack_set_error(conn, QPACK_ERR_MEMORY, QPACK_REASON_MEMORY_LIMIT,
                        0, 0, 0, "dynamic table name allocation failed");
        return QPACK_ERR_MEMORY;
    }
    memcpy(name_copy, name, name_len);
    name_copy[name_len] = '\0';

    value_copy = qpack_alloc(conn, value_len + 1);
    if (value_copy == NULL) {
        qpack_free_accounted(conn, name_copy, name_len + 1);
        qpack_set_error(conn, QPACK_ERR_MEMORY, QPACK_REASON_MEMORY_LIMIT,
                        0, 0, 0, "dynamic table value allocation failed");
        return QPACK_ERR_MEMORY;
    }
    memcpy(value_copy, value, value_len);
    value_copy[value_len] = '\0';

    while ((uint64_t)conn->table_size + entry_size > conn->table_capacity) {
        QpackStatus status = evict_oldest(conn);
        if (status != QPACK_OK) {
            qpack_free_accounted(conn, name_copy, name_len + 1);
            qpack_free_accounted(conn, value_copy, value_len + 1);
            return status;
        }
    }

    if (conn->table_count == conn->table_slot_cap) {
        /* The capacity accounting makes this unreachable for conforming limits. */
        qpack_free_accounted(conn, name_copy, name_len + 1);
        qpack_free_accounted(conn, value_copy, value_len + 1);
        qpack_set_error(conn, QPACK_ERR_PROTOCOL, QPACK_REASON_INVALID_INSTRUCTION,
                        0, 0, 0, "dynamic table slot overflow");
        return QPACK_ERR_PROTOCOL;
    }

    slot_index = (conn->table_head + conn->table_count) % conn->table_slot_cap;
    slot = &conn->table_slots[slot_index];
    memset(slot, 0, sizeof(*slot));
    slot->name = name_copy;
    slot->value = value_copy;
    slot->name_len = (uint32_t)name_len;
    slot->value_len = (uint32_t)value_len;
    slot->entry_size = entry_size;
    slot->absolute_index = conn->insert_count;

    conn->insert_count++;
    conn->table_count++;
    conn->table_size += entry_size;
    return QPACK_OK;
}
