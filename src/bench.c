#include "qpack/qpack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TARGET_BYTES (256ull * 1024ull * 1024ull)
#define MEMORY_LIMIT_BYTES (24u * 1024u)

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static size_t append_bytes(uint8_t *buffer, size_t offset, size_t capacity,
                           const void *bytes, size_t length)
{
    if (offset + length > capacity) {
        return 0;
    }
    memcpy(buffer + offset, bytes, length);
    return offset + length;
}

static size_t append_prefixed(uint8_t *buffer, size_t offset, size_t capacity,
                             unsigned prefix_bits, uint8_t leading,
                             uint64_t value)
{
    uint64_t maximum = (1ULL << prefix_bits) - 1;
    if (value < maximum) {
        uint8_t first = (uint8_t)(leading | value);
        return append_bytes(buffer, offset, capacity, &first, 1);
    }

    uint8_t first = (uint8_t)(leading | maximum);
    offset = append_bytes(buffer, offset, capacity, &first, 1);
    uint64_t remaining = value - maximum;
    do {
        uint8_t byte = (uint8_t)(remaining & 0x7f);
        remaining >>= 7;
        if (remaining != 0) {
            byte |= 0x80;
        }
        offset = append_bytes(buffer, offset, capacity, &byte, 1);
    } while (remaining != 0);
    return offset;
}

static size_t append_string(uint8_t *buffer, size_t offset, size_t capacity,
                           const char *value)
{
    size_t length = strlen(value);
    offset = append_prefixed(buffer, offset, capacity, 7, 0x00, length);
    return append_bytes(buffer, offset, capacity, value, length);
}

/* A fixed non-dynamic block covering static indexed, static name literal,
 * inline literal name, and short/long value forms. */
static size_t make_workload_block(uint8_t *buffer, size_t capacity)
{
    size_t offset = 0;
    const char accept_encoding[] = "gzip, deflate, br";
    const char request_id[] = "123e4567-e89b-12d3-a456-426614174000";

    offset = append_bytes(buffer, offset, capacity, "\x00\x00", 2);

    /* :method: GET, static index 17. */
    offset = append_bytes(buffer, offset, capacity, "\xd1", 1);

    /* :path: /, static index 1. */
    offset = append_bytes(buffer, offset, capacity, "\xc1", 1);

    /* :status: 200, static index 25. */
    offset = append_bytes(buffer, offset, capacity, "\xd9", 1);

    /* :authority: example.com, literal with static name index 0. */
    offset = append_bytes(buffer, offset, capacity, "\x50", 1);
    offset = append_string(buffer, offset, capacity, "example.com");

    /* accept-encoding with static name index 31, whose 4-bit prefix needs continuation. */
    offset = append_bytes(buffer, offset, capacity, "\x5f\x10", 2);
    offset = append_string(buffer, offset, capacity, accept_encoding);

    /* x-request-id with a 12-byte literal name and a 36-byte value. */
    offset = append_prefixed(buffer, offset, capacity, 3, 0x20, 12);
    offset = append_bytes(buffer, offset, capacity, "x-request-id", 12);
    offset = append_string(buffer, offset, capacity, request_id);

    /* x-content-type-options: nosniff, static index 61. */
    offset = append_bytes(buffer, offset, capacity, "\xfd", 1);

    return offset;
}

int main(int argc, char **argv)
{
    uint64_t target_bytes = TARGET_BYTES;
    int warmup_iterations = 20000;
    int as_json = 0;
    int enforce_gates = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bytes") == 0 && i + 1 < argc) {
            target_bytes = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup_iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--json") == 0) {
            as_json = 1;
        } else if (strcmp(argv[i], "--gates") == 0) {
            enforce_gates = 1;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    QpackConfig config;
    qpack_config_default(&config);
    QpackConn *conn = qpack_conn_new(&config);
    if (conn == NULL) {
        fprintf(stderr, "qpack_conn_new failed\n");
        return 1;
    }

    uint8_t block[256];
    size_t block_len = make_workload_block(block, sizeof(block));
    if (block_len == 0) {
        fprintf(stderr, "workload block construction failed\n");
        qpack_conn_free(conn);
        return 1;
    }

    QpackFieldSet fields;
    for (int i = 0; i < warmup_iterations; i++) {
        QpackStatus status = qpack_decode_block(conn, 4, block, block_len, &fields);
        if (status != QPACK_OK) {
            const QpackError *error = qpack_conn_error(conn);
            fprintf(stderr, "warmup decode failed: %s %s\n",
                    qpack_status_name(status), qpack_reason_name((QpackReason)error->reason));
            qpack_conn_free(conn);
            return 1;
        }
    }

    uint64_t start = monotonic_ns();
    uint64_t processed = 0;
    uint64_t calls = 0;
    while (processed < target_bytes) {
        QpackStatus status = qpack_decode_block(conn, 4, block, block_len, &fields);
        if (status != QPACK_OK) {
            const QpackError *error = qpack_conn_error(conn);
            fprintf(stderr, "timed decode failed at call %llu: %s %s\n",
                    (unsigned long long)calls, qpack_status_name(status),
                    qpack_reason_name((QpackReason)error->reason));
            qpack_conn_free(conn);
            return 1;
        }
        processed += block_len;
        calls++;
    }
    uint64_t elapsed_ns = monotonic_ns() - start;
    double seconds = (double)elapsed_ns / 1000000000.0;
    double decimal_mb_per_second = ((double)processed / 1000000.0) / seconds;
    double mebibytes_per_second = ((double)processed / (1024.0 * 1024.0)) / seconds;
    size_t memory_peak = qpack_conn_memory_peak_bytes(conn);
    size_t memory_live = qpack_conn_memory_bytes(conn);

    if (as_json) {
        printf("{\n");
        printf("  \"block_bytes\": %zu,\n", block_len);
        printf("  \"calls\": %llu,\n", (unsigned long long)calls);
        printf("  \"processed_bytes\": %llu,\n", (unsigned long long)processed);
        printf("  \"elapsed_seconds\": %.6f,\n", seconds);
        printf("  \"mb_per_second\": %.3f,\n", decimal_mb_per_second);
        printf("  \"mib_per_second\": %.3f,\n", mebibytes_per_second);
        printf("  \"memory_live_bytes\": %zu,\n", memory_live);
        printf("  \"memory_peak_bytes\": %zu,\n", memory_peak);
        printf("  \"memory_limit_bytes\": %u,\n", MEMORY_LIMIT_BYTES);
        printf("  \"throughput_gate_mbps\": 200.0,\n");
        printf("  \"memory_gate_bytes\": %u\n", MEMORY_LIMIT_BYTES);
        printf("}\n");
    } else {
        printf("block=%zu bytes calls=%llu processed=%llu bytes\n",
               block_len, (unsigned long long)calls,
               (unsigned long long)processed);
        printf("elapsed=%.3fs throughput=%.2f MB/s (%.2f MiB/s)\n",
               seconds, decimal_mb_per_second, mebibytes_per_second);
        printf("connection memory live=%zu peak=%zu bytes (gate <%u)\n",
               memory_live, memory_peak, MEMORY_LIMIT_BYTES);
    }

    int failed = 0;
    if (enforce_gates) {
        if (decimal_mb_per_second < 200.0) {
            fprintf(stderr, "throughput gate failed: %.2f MB/s < 200\n",
                    decimal_mb_per_second);
            failed = 1;
        }
        if (memory_peak >= MEMORY_LIMIT_BYTES) {
            fprintf(stderr, "memory gate failed: peak=%zu >= %u\n",
                    memory_peak, MEMORY_LIMIT_BYTES);
            failed = 1;
        }
    }

    qpack_conn_free(conn);
    return failed;
}
