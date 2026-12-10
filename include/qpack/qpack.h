#ifndef QPACK_QPACK_H
#define QPACK_QPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QPACK_API_VERSION 1

/*
 * Return codes.  Wire-level QPACK failures carry the HTTP/3 QPACK error code
 * in QpackError.code and a stable detailed reason in QpackError.reason.
 */
typedef enum QpackStatus {
    QPACK_OK = 0,
    QPACK_BLOCKED = 1,
    QPACK_ERR_ARGUMENT = 10,
    QPACK_ERR_TRUNCATED = 11,
    QPACK_ERR_INTEGER = 12,
    QPACK_ERR_STRING = 13,
    QPACK_ERR_HUFFMAN = 14,
    QPACK_ERR_STATIC_INDEX = 15,
    QPACK_ERR_DYNAMIC_INDEX = 16,
    QPACK_ERR_EVICTED = 17,
    QPACK_ERR_RIC = 18,
    QPACK_ERR_BASE = 19,
    QPACK_ERR_CAPACITY = 20,
    QPACK_ERR_ENTRY_TOO_LARGE = 21,
    QPACK_ERR_BLOCKED_LIMIT = 22,
    QPACK_ERR_STREAM_EXISTS = 23,
    QPACK_ERR_NO_PENDING = 24,
    QPACK_ERR_MEMORY = 25,
    QPACK_ERR_TOO_LARGE = 26,
    QPACK_ERR_PROTOCOL = 27,
    QPACK_ERR_ENCODER_STREAM = 0x0201,
    QPACK_ERR_DECOMPRESSION = 0x0200
} QpackStatus;

typedef enum QpackReason {
    QPACK_REASON_NONE = 0,
    QPACK_REASON_TRUNCATED,
    QPACK_REASON_INTEGER_OVERFLOW,
    QPACK_REASON_STRING_TOO_LONG,
    QPACK_REASON_HUFFMAN,
    QPACK_REASON_INVALID_STATIC_INDEX,
    QPACK_REASON_INVALID_DYNAMIC_INDEX,
    QPACK_REASON_ENTRY_EVICTED,
    QPACK_REASON_REQUIRED_INSERT_COUNT_WRAP,
    QPACK_REASON_REQUIRED_INSERT_COUNT_TOO_SMALL,
    QPACK_REASON_RIC_MISMATCH,
    QPACK_REASON_INVALID_BASE,
    QPACK_REASON_NEGATIVE_BASE,
    QPACK_REASON_CAPACITY_EXCEEDED_LIMIT,
    QPACK_REASON_ENTRY_LARGER_THAN_CAPACITY,
    QPACK_REASON_TOO_MANY_BLOCKED_STREAMS,
    QPACK_REASON_DUPLICATE_PENDING_STREAM,
    QPACK_REASON_NO_PENDING_BLOCK,
    QPACK_REASON_MEMORY_LIMIT,
    QPACK_REASON_FIELD_SECTION_TOO_LARGE,
    QPACK_REASON_INVALID_INSTRUCTION,
    QPACK_REASON_EMPTY_FIELD_NAME
} QpackReason;

typedef struct QpackConfig {
    /* Decoder-advertised SETTINGS_QPACK_MAX_TABLE_CAPACITY. */
    uint32_t max_table_capacity;

    /* Decoder-advertised SETTINGS_QPACK_BLOCKED_STREAMS. */
    uint32_t max_blocked_streams;

    /* Maximum complete encoded field section accepted for one call. */
    uint32_t max_block_bytes;

    /* Maximum decoded field-section size using RFC 9114's 32-byte overhead. */
    uint32_t max_field_section_bytes;

    /*
     * Hard cap for library-owned variable state, including the connection
     * object and live allocations.  Zero selects the implementation default.
     */
    uint32_t memory_limit_bytes;

    uint32_t flags;
} QpackConfig;

typedef struct QpackField {
    const uint8_t *name;
    size_t name_len;
    const uint8_t *value;
    size_t value_len;

    /* Bit 0 is the QPACK never-indexed (N) bit. */
    uint8_t flags;
} QpackField;

typedef struct QpackFieldSet {
    /*
     * Points inside the QpackConn staging area.  The pointers and array are
     * valid until the next successful decode or connection destruction.
     * Copy the fields before another decode call if the caller needs them.
     */
    const QpackField *fields;
    size_t count;
} QpackFieldSet;

typedef struct QpackError {
    int status;
    int reason;
    uint64_t stream_id;
    size_t offset;
    uint64_t required_insert_count;
    char message[128];
} QpackError;

typedef struct QpackConn QpackConn;

void qpack_config_default(QpackConfig *config);

/* Creates an isolated decoder connection.  NULL config uses safe defaults. */
QpackConn *qpack_conn_new(const QpackConfig *config);
void qpack_conn_free(QpackConn *conn);

/*
 * Processes one contiguous segment of the QPACK encoder stream.  Earlier
 * complete instructions are applied in order.  A truncated final instruction
 * is reported as QPACK_ERR_TRUNCATED without partial table mutation for that
 * instruction.  Callers feeding arbitrary chunks should pass complete encoder
 * instructions or use qpack_conn_feed_encoder_chunk below.
 */
QpackStatus qpack_conn_feed_encoder(QpackConn *conn,
                                    const uint8_t *data,
                                    size_t len);

/*
 * Decodes a complete QPACK field section for stream_id.  On QPACK_BLOCKED the
 * block is retained internally and qpack_conn_resume_header retries it after
 * encoder-stream updates.  A successful result is published only after every
 * representation has been decoded.
 */
QpackStatus qpack_conn_feed_header(QpackConn *conn,
                                    uint64_t stream_id,
                                    const uint8_t *block,
                                    size_t len,
                                    QpackFieldSet *out);

QpackStatus qpack_conn_resume_header(QpackConn *conn,
                                     uint64_t stream_id,
                                     QpackFieldSet *out);

/*
 * Releases the pending block for stream_id immediately and appends a QPACK
 * Stream Cancellation instruction to the decoder output queue.  It is safe to
 * call for a stream without a pending block.
 */
QpackStatus qpack_conn_cancel_stream(QpackConn *conn, uint64_t stream_id);

/* Copies and clears queued Section Acknowledgment / Stream Cancellation bytes. */
QpackStatus qpack_conn_take_decoder(QpackConn *conn,
                                    uint8_t *out,
                                    size_t capacity,
                                    size_t *out_len);

const QpackError *qpack_conn_error(const QpackConn *conn);
const char *qpack_status_name(QpackStatus status);
const char *qpack_reason_name(QpackReason reason);

size_t qpack_conn_memory_bytes(const QpackConn *conn);
size_t qpack_conn_memory_peak_bytes(const QpackConn *conn);
uint64_t qpack_conn_insert_count(const QpackConn *conn);
size_t qpack_conn_dynamic_table_size(const QpackConn *conn);
uint32_t qpack_conn_dynamic_table_capacity(const QpackConn *conn);
size_t qpack_conn_pending_count(const QpackConn *conn);

/*
 * Stateless-style complete-block decode.  It does not retain a blocked block,
 * but it does append a Section Acknowledgment for a successful dynamic block.
 * The returned field set uses the same per-connection staging lifetime.
 */
QpackStatus qpack_decode_block(QpackConn *conn,
                               uint64_t stream_id,
                               const uint8_t *block,
                               size_t len,
                               QpackFieldSet *out);

#ifdef __cplusplus
}
#endif

#endif
