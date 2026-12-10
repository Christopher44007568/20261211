#include "qpack_internal.h"

#include <string.h>

static int find_pending(const QpackConn *conn, uint64_t stream_id)
{
    size_t i;
    for (i = 0; i < conn->pending_count; i++) {
        if (conn->pending[i].stream_id == stream_id) {
            return (int)i;
        }
    }
    return -1;
}

static QpackStatus grow_pending(QpackConn *conn)
{
    if (conn->pending_count < conn->pending_cap) {
        return QPACK_OK;
    }
    size_t new_cap = conn->pending_cap == 0 ? 8 : conn->pending_cap * 2;
    QpackPendingBlock *new_pending = qpack_realloc_accounted(
        conn, conn->pending,
        conn->pending_cap * sizeof(QpackPendingBlock),
        new_cap * sizeof(QpackPendingBlock));
    if (new_pending == NULL) {
        return QPACK_ERR_MEMORY;
    }
    conn->pending = new_pending;
    conn->pending_cap = new_cap;
    return QPACK_OK;
}

static void remove_pending(QpackConn *conn, size_t index)
{
    if (index >= conn->pending_count) {
        return;
    }

    qpack_free_accounted(conn, conn->pending[index].block,
                         conn->pending[index].block_len);
    conn->pending[index] = conn->pending[conn->pending_count - 1];
    conn->pending_count--;
}

static size_t count_blocked(const QpackConn *conn)
{
    size_t count = 0;
    size_t i;
    for (i = 0; i < conn->pending_count; i++) {
        if (conn->pending[i].blocked) {
            count++;
        }
    }
    return count;
}

static QpackStatus append_cancellation(QpackConn *conn, uint64_t stream_id)
{
    QpackBuffer control = {0};
    QpackStatus status = qpack_append_prefixed_integer(
        conn, &control, 0x40, 6, stream_id);
    if (status == QPACK_OK) {
        if (qpack_append_decoder_bytes(conn, control.data, control.len) != 0) {
            status = QPACK_ERR_MEMORY;
        }
    }
    qpack_free_accounted(conn, control.data, control.cap);
    return status;
}

QpackStatus qpack_feed_header_internal(QpackConn *conn,
                                     uint64_t stream_id,
                                     const uint8_t *block,
                                     size_t len,
                                     QpackFieldSet *out)
{
    uint8_t *block_copy;
    QpackStatus status;
    size_t pending_index;

    if (find_pending(conn, stream_id) >= 0) {
        qpack_set_error(conn, QPACK_ERR_STREAM_EXISTS,
                        QPACK_REASON_DUPLICATE_PENDING_STREAM, stream_id, 0, 0,
                        "a pending header block already exists for stream");
        return QPACK_ERR_STREAM_EXISTS;
    }

    block_copy = qpack_alloc(conn, len);
    if (block_copy == NULL) {
        qpack_set_error(conn, QPACK_ERR_MEMORY, QPACK_REASON_MEMORY_LIMIT,
                        stream_id, 0, 0, "header block copy allocation failed");
        return QPACK_ERR_MEMORY;
    }
    memcpy(block_copy, block, len);

    status = grow_pending(conn);
    if (status != QPACK_OK) {
        qpack_free_accounted(conn, block_copy, len);
        return status;
    }

    pending_index = conn->pending_count;
    conn->pending[pending_index].stream_id = stream_id;
    conn->pending[pending_index].required_insert_count = 0;
    conn->pending[pending_index].block = block_copy;
    conn->pending[pending_index].block_len = len;
    conn->pending[pending_index].blocked = 0;
    conn->pending_count++;

    status = qpack_decode_block_internal(conn, stream_id, block, len, out);
    if (status == QPACK_OK) {
        remove_pending(conn, pending_index);
        return QPACK_OK;
    }

    if (status == QPACK_BLOCKED) {
        conn->pending[pending_index].blocked = 1;
        conn->pending[pending_index].required_insert_count =
            conn->error.required_insert_count;

        if (conn->config.max_blocked_streams != 0 &&
            count_blocked(conn) > conn->config.max_blocked_streams) {
            uint64_t required =
                conn->pending[pending_index].required_insert_count;
            remove_pending(conn, pending_index);
            qpack_set_error(conn, QPACK_ERR_BLOCKED_LIMIT,
                            QPACK_REASON_TOO_MANY_BLOCKED_STREAMS,
                            stream_id, 0,
                            required,
                            "decoder blocked-stream limit exceeded");
            return QPACK_ERR_BLOCKED_LIMIT;
        }
        return QPACK_BLOCKED;
    }

    remove_pending(conn, pending_index);
    return status;
}

QpackStatus qpack_resume_header_internal(QpackConn *conn,
                                         uint64_t stream_id,
                                         QpackFieldSet *out)
{
    int index = find_pending(conn, stream_id);
    QpackPendingBlock *pending;
    QpackStatus status;

    if (index < 0) {
        qpack_set_error(conn, QPACK_ERR_NO_PENDING,
                        QPACK_REASON_NO_PENDING_BLOCK, stream_id, 0, 0,
                        "no pending header block for stream");
        return QPACK_ERR_NO_PENDING;
    }

    pending = &conn->pending[index];
    status = qpack_decode_block_internal(conn, stream_id,
                                        pending->block,
                                        pending->block_len, out);
    if (status == QPACK_OK) {
        remove_pending(conn, (size_t)index);
        return QPACK_OK;
    }
    if (status == QPACK_BLOCKED) {
        pending->blocked = 1;
        pending->required_insert_count = conn->error.required_insert_count;
        return QPACK_BLOCKED;
    }

    remove_pending(conn, (size_t)index);
    return status;
}

QpackStatus qpack_cancel_stream_internal(QpackConn *conn, uint64_t stream_id)
{
    int index = find_pending(conn, stream_id);
    QpackStatus status;

    if (index >= 0) {
        remove_pending(conn, (size_t)index);
    }

    status = append_cancellation(conn, stream_id);
    if (status != QPACK_OK) {
        return status;
    }

    conn->error.status = QPACK_OK;
    conn->error.reason = QPACK_REASON_NONE;
    conn->error.stream_id = 0;
    conn->error.offset = 0;
    conn->error.required_insert_count = 0;
    conn->error.message[0] = '\0';
    return QPACK_OK;
}
