#include "qpack/qpack.h"
#include "qpack_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int tests_run = 0;
static int tests_failed = 0;

#define CHECK(condition) do { \
    tests_run++; \
    if (!(condition)) { \
        tests_failed++; \
        fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #condition); \
    } \
} while (0)

static const uint8_t *hex_bytes(const char *hex, size_t *length)
{
    static uint8_t buffers[8][4096];
    static unsigned next_buffer;
    uint8_t *buffer = buffers[next_buffer++ % 8];
    size_t count = 0;
    unsigned value;
    while (*hex != '\0') {
        while (*hex == ' ' || *hex == '\n' || *hex == '\t') {
            hex++;
        }
        if (*hex == '\0') {
            break;
        }
        if (sscanf(hex, "%2x", &value) != 1) {
            return NULL;
        }
        buffer[count++] = (uint8_t)value;
        hex += 2;
    }
    *length = count;
    return buffer;
}

static int field_equals(const QpackField *field, const char *name,
                        const char *value)
{
    size_t name_len = strlen(name);
    size_t value_len = strlen(value);
    return field->name_len == name_len &&
           field->value_len == value_len &&
           memcmp(field->name, name, name_len) == 0 &&
           memcmp(field->value, value, value_len) == 0;
}

static void take_control(QpackConn *conn, const uint8_t *expected,
                         size_t expected_len)
{
    uint8_t buffer[256];
    size_t actual_len = 0;
    QpackStatus status = qpack_conn_take_decoder(conn, buffer, sizeof(buffer),
                                                 &actual_len);
    CHECK(status == QPACK_OK);
    CHECK(actual_len == expected_len);
    if (actual_len == expected_len) {
        CHECK(memcmp(buffer, expected, expected_len) == 0);
    }
}

static void test_huffman_primitive(void)
{
    uint8_t output[16];
    size_t output_len = 999;
    QpackReason reason = QPACK_REASON_NONE;
    uint8_t slash = 0x63;
    CHECK(qpack_huffman_decode(&slash, 1, output, sizeof(output),
                                &output_len, &reason) == QPACK_OK);
    CHECK(output_len == 1);
    CHECK(output[0] == '/');

    uint8_t eos[4] = {0xff, 0xff, 0xff, 0xff};
    output_len = 999;
    CHECK(qpack_huffman_decode(eos, sizeof(eos), output, sizeof(output),
                                &output_len, &reason) == QPACK_ERR_HUFFMAN);
}

static void test_rfc_b1_static_literal(void)
{
    size_t len;
    const uint8_t *block = hex_bytes(
        "0000 510b 2f696e6465782e68746d6c", &len);
    QpackConn *conn = qpack_conn_new(NULL);
    QpackFieldSet fields;
    CHECK(conn != NULL);
    CHECK(qpack_decode_block(conn, 0, block, len, &fields) == QPACK_OK);
    CHECK(fields.count == 1);
    CHECK(field_equals(&fields.fields[0], ":path", "/index.html"));
    take_control(conn, (const uint8_t *)"", 0);
    CHECK(qpack_conn_memory_peak_bytes(conn) < 24u * 1024u);
    qpack_conn_free(conn);
}

static void test_rfc_b2_dynamic_and_ack(void)
{
    size_t enc_len, block_len;
    const uint8_t *encoder = hex_bytes(
        "3fbd01 "
        "c00f7777772e6578616d706c652e636f6d "
        "c10c2f73616d706c652f70617468", &enc_len);
    const uint8_t *block = hex_bytes("0381 10 11", &block_len);
    QpackConn *conn = qpack_conn_new(NULL);
    QpackFieldSet fields;
    CHECK(qpack_conn_feed_encoder(conn, encoder, enc_len) == QPACK_OK);
    CHECK(qpack_conn_insert_count(conn) == 2);
    CHECK(qpack_conn_dynamic_table_size(conn) == 106);
    CHECK(qpack_conn_dynamic_table_capacity(conn) == 220);

    CHECK(qpack_decode_block(conn, 4, block, block_len, &fields) == QPACK_OK);
    CHECK(fields.count == 2);
    CHECK(field_equals(&fields.fields[0], ":authority", "www.example.com"));
    CHECK(field_equals(&fields.fields[1], ":path", "/sample/path"));
    uint8_t expected_ack[] = {0x84};
    take_control(conn, expected_ack, sizeof(expected_ack));
    CHECK(qpack_conn_memory_peak_bytes(conn) < 24u * 1024u);
    qpack_conn_free(conn);
}

static void test_blocking_resume_and_cancel(void)
{
    size_t enc_len, block_len;
    const uint8_t *encoder = hex_bytes(
        "3fbd01 "
        "c00f7777772e6578616d706c652e636f6d "
        "c10c2f73616d706c652f70617468", &enc_len);
    const uint8_t *block = hex_bytes("0381 10 11", &block_len);
    QpackConn *conn = qpack_conn_new(NULL);
    QpackFieldSet fields;

    CHECK(qpack_conn_feed_header(conn, 4, block, block_len, &fields) ==
          QPACK_BLOCKED);
    CHECK(qpack_conn_pending_count(conn) == 1);
    CHECK(qpack_conn_feed_encoder(conn, encoder, enc_len) == QPACK_OK);
    CHECK(qpack_conn_resume_header(conn, 4, &fields) == QPACK_OK);
    CHECK(qpack_conn_pending_count(conn) == 0);
    CHECK(fields.count == 2);
    CHECK(field_equals(&fields.fields[0], ":authority", "www.example.com"));
    uint8_t expected_ack[] = {0x84};
    take_control(conn, expected_ack, sizeof(expected_ack));

    qpack_conn_free(conn);

    QpackConn *cancel_conn = qpack_conn_new(NULL);
    CHECK(qpack_conn_feed_header(cancel_conn, 8, block, block_len, &fields) ==
          QPACK_BLOCKED);
    uint8_t expected_cancel[] = {0x48};
    CHECK(qpack_conn_cancel_stream(cancel_conn, 8) == QPACK_OK);
    take_control(cancel_conn, expected_cancel, sizeof(expected_cancel));
    CHECK(qpack_conn_pending_count(cancel_conn) == 0);
    CHECK(qpack_conn_memory_peak_bytes(cancel_conn) < 24u * 1024u);
    qpack_conn_free(cancel_conn);
}

static void test_duplicate_eviction_and_isolation(void)
{
    size_t b2_len, b3_len, dup_len, b4_len, b5_len;
    const uint8_t *b2 = hex_bytes(
        "3fbd01 c00f7777772e6578616d706c652e636f6d "
        "c10c2f73616d706c652f70617468", &b2_len);
    const uint8_t *b3 = hex_bytes(
        "4a637573746f6d2d6b65790c637573746f6d2d76616c7565", &b3_len);
    const uint8_t *dup = hex_bytes("02", &dup_len);
    const uint8_t *b4 = hex_bytes("0500 80 c1 81", &b4_len);
    const uint8_t *b5 = hex_bytes(
        "810d637573746f6d2d76616c756532", &b5_len);

    QpackConn *conn = qpack_conn_new(NULL);
    QpackFieldSet fields;
    CHECK(qpack_conn_feed_encoder(conn, b2, b2_len) == QPACK_OK);
    CHECK(qpack_conn_feed_encoder(conn, b3, b3_len) == QPACK_OK);
    CHECK(qpack_conn_feed_encoder(conn, dup, dup_len) == QPACK_OK);
    CHECK(qpack_conn_insert_count(conn) == 4);
    CHECK(qpack_conn_dynamic_table_size(conn) == 217);

    CHECK(qpack_decode_block(conn, 8, b4, b4_len, &fields) == QPACK_OK);
    CHECK(fields.count == 3);
    CHECK(field_equals(&fields.fields[0], ":authority", "www.example.com"));
    CHECK(field_equals(&fields.fields[1], ":path", "/"));
    CHECK(field_equals(&fields.fields[2], "custom-key", "custom-value"));
    uint8_t expected_ack[] = {0x88};
    take_control(conn, expected_ack, sizeof(expected_ack));

    CHECK(qpack_conn_feed_encoder(conn, b5, b5_len) == QPACK_OK);
    CHECK(qpack_conn_insert_count(conn) == 5);
    CHECK(qpack_conn_dynamic_table_size(conn) == 215);

    QpackConn *other = qpack_conn_new(NULL);
    CHECK(qpack_conn_insert_count(other) == 0);
    CHECK(qpack_conn_dynamic_table_size(other) == 0);
    CHECK(qpack_conn_feed_header(other, 8, b4, b4_len, &fields) ==
          QPACK_BLOCKED);
    CHECK(qpack_conn_cancel_stream(other, 8) == QPACK_OK);
    uint8_t expected_cancel[] = {0x48};
    take_control(other, expected_cancel, sizeof(expected_cancel));
    CHECK(qpack_conn_pending_count(other) == 0);
    qpack_conn_free(other);
    qpack_conn_free(conn);
}

static void test_chunked_encoder_bytes(void)
{
    size_t enc_len, block_len;
    const uint8_t *encoder = hex_bytes(
        "3fbd01 c00f7777772e6578616d706c652e636f6d "
        "c10c2f73616d706c652f70617468", &enc_len);
    const uint8_t *block = hex_bytes("0381 10 11", &block_len);
    QpackConn *conn = qpack_conn_new(NULL);
    QpackFieldSet fields;

    for (size_t i = 0; i < enc_len; i++) {
        CHECK(qpack_conn_feed_encoder(conn, encoder + i, 1) == QPACK_OK);
    }
    CHECK(qpack_conn_insert_count(conn) == 2);
    CHECK(qpack_decode_block(conn, 4, block, block_len, &fields) == QPACK_OK);
    CHECK(fields.count == 2);
    CHECK(field_equals(&fields.fields[1], ":path", "/sample/path"));
    qpack_conn_free(conn);
}

static void test_error_reasons(void)
{
    size_t len;
    QpackConn *conn = qpack_conn_new(NULL);
    QpackFieldSet fields;

    const uint8_t *empty_name = hex_bytes("0000 2000", &len);
    CHECK(qpack_decode_block(conn, 4, empty_name, len, &fields) ==
          QPACK_ERR_DECOMPRESSION);
    CHECK(qpack_conn_error(conn)->reason == QPACK_REASON_EMPTY_FIELD_NAME);

    static const uint8_t invalid_static[] = {0x00, 0x00, 0xff, 0x24};
    CHECK(qpack_decode_block(conn, 4, invalid_static, sizeof(invalid_static),
                             &fields) == QPACK_ERR_DECOMPRESSION);
    CHECK(qpack_conn_error(conn)->reason == QPACK_REASON_INVALID_STATIC_INDEX);

    static const uint8_t truncated[] = {0x00, 0x00, 0x51};
    CHECK(qpack_decode_block(conn, 4, truncated, sizeof(truncated), &fields) ==
          QPACK_ERR_DECOMPRESSION);
    CHECK(qpack_conn_error(conn)->reason == QPACK_REASON_TRUNCATED);

    QpackConfig limited;
    qpack_config_default(&limited);
    limited.max_table_capacity = 128;
    QpackConn *limited_conn = qpack_conn_new(&limited);
    static const uint8_t too_large_capacity[] = {0x3f, 0xe1, 0x01}; /* 220 */
    CHECK(qpack_conn_feed_encoder(limited_conn, too_large_capacity,
                                  sizeof(too_large_capacity)) ==
          QPACK_ERR_ENCODER_STREAM);
    CHECK(qpack_conn_error(limited_conn)->reason ==
          QPACK_REASON_CAPACITY_EXCEEDED_LIMIT);
    qpack_conn_free(limited_conn);
    qpack_conn_free(conn);
}

int main(void)
{
    test_huffman_primitive();
    test_rfc_b1_static_literal();
    test_rfc_b2_dynamic_and_ack();
    test_blocking_resume_and_cancel();
    test_duplicate_eviction_and_isolation();
    test_chunked_encoder_bytes();
    test_error_reasons();

    printf("qpack tests: %d checks, %d failures\n", tests_run, tests_failed);
    return tests_failed == 0 ? 0 : 1;
}
