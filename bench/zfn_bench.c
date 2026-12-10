#define _POSIX_C_SOURCE 200809L

#include "zfn/zfn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PAYLOAD_SIZE (64u * 1024u)
#define BLOCK_COUNT_PER_FRAME 2u
#define FRAME_UNIT_SIZE (10u + BLOCK_COUNT_PER_FRAME * (3u + PAYLOAD_SIZE) + 4u)
#define THROUGHPUT_GATE_MBPS 400.0

typedef struct bench_context {
    uint64_t frame_events;
    uint64_t bad_events;
} bench_context;

static void bench_event(void *user_data, const zfn_event *event) {
    bench_context *context = (bench_context *)user_data;
    if (event->kind == ZFN_RECORD_FRAME) {
        ++context->frame_events;
    } else {
        ++context->bad_events;
    }
}

static double elapsed_seconds(const struct timespec *start, const struct timespec *end) {
    return (double)(end->tv_sec - start->tv_sec) +
           (double)(end->tv_nsec - start->tv_nsec) / 1000000000.0;
}

static void write_u8(uint8_t *p, uint8_t value) { p[0] = value; }

static void write_le24(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
}

static void write_le32(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
    p[3] = (uint8_t)(value >> 24);
}

static uint8_t *build_unit(void) {
    uint8_t *unit = (uint8_t *)calloc(1, FRAME_UNIT_SIZE);
    if (unit == NULL) {
        fprintf(stderr, "out of memory building benchmark frame\n");
        return NULL;
    }
    size_t pos = 0;
    static const uint8_t magic[4] = {0x28, 0xB5, 0x2F, 0xFD};
    memcpy(unit + pos, magic, 4);
    pos += 4;
    write_u8(unit + pos++, 0x07);  /* non-single, checksum, 4-byte dictionary ID */
    write_u8(unit + pos++, 0x00);  /* window descriptor: 1 KiB */
    write_le32(unit + pos, 0x00000001u);
    pos += 4;

    for (unsigned block = 0; block < BLOCK_COUNT_PER_FRAME; ++block) {
        int last = block + 1 == BLOCK_COUNT_PER_FRAME;
        uint32_t header = (uint32_t)(last ? 1 : 0) |
                          (0u << 1) | (PAYLOAD_SIZE << 3);
        write_le24(unit + pos, header);
        pos += 3;
        memset(unit + pos, (int)(0x40 + block), PAYLOAD_SIZE);
        pos += PAYLOAD_SIZE;
    }

    write_le32(unit + pos, 0x12345678u);
    pos += 4;
    if (pos != FRAME_UNIT_SIZE) {
        fprintf(stderr, "benchmark frame size mismatch: %zu != %u\n",
                pos, FRAME_UNIT_SIZE);
        free(unit);
        return NULL;
    }
    return unit;
}

static int write_report(const char *path, uint64_t bytes, size_t chunk_size,
                       int runs, double best_mbps, double mean_mbps,
                       double best_seconds, uint64_t frames, uint64_t blocks,
                       size_t state_bytes, int passed, long cpus) {
    FILE *file = path == NULL ? stdout : fopen(path, "w");
    if (file == NULL) {
        perror("fopen report");
        return 1;
    }
    fprintf(file,
            "{\n"
            "  \"tool\": \"zfn_bench\",\n"
            "  \"bytes\": %llu,\n"
            "  \"chunk_size\": %zu,\n"
            "  \"runs\": %d,\n"
            "  \"frames\": %llu,\n"
            "  \"blocks\": %llu,\n"
            "  \"navigator_state_bytes\": %zu,\n"
            "  \"memory_limit_bytes\": %u,\n"
            "  \"throughput_gate_mbps\": %.1f,\n"
            "  \"best_seconds\": %.6f,\n"
            "  \"best_mbps_decimal\": %.3f,\n"
            "  \"mean_mbps_decimal\": %.3f,\n"
            "  \"best_mibps\": %.3f,\n"
            "  \"cpus\": %ld,\n"
            "  \"passed\": %s\n"
            "}\n",
            (unsigned long long)bytes, chunk_size, runs,
            (unsigned long long)frames, (unsigned long long)blocks,
            state_bytes, (unsigned)ZFN_NAVIGATOR_LIMIT_BYTES,
            THROUGHPUT_GATE_MBPS, best_seconds, best_mbps, mean_mbps,
            best_mbps * 1000000.0 / (1024.0 * 1024.0), cpus,
            passed ? "true" : "false");
    if (path != NULL) fclose(file);
    return 0;
}

int main(int argc, char **argv) {
    uint64_t target_bytes = 128u * 1024u * 1024u;
    size_t chunk_size = 64u * 1024u;
    int runs = 3;
    const char *report_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bytes") == 0 && i + 1 < argc) {
            target_bytes = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--chunk-size") == 0 && i + 1 < argc) {
            chunk_size = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--report") == 0 && i + 1 < argc) {
            report_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: bench_zfn [--bytes N] [--chunk-size N] [--runs N] [--report PATH]\n");
            return 0;
        } else {
            fprintf(stderr, "unknown or incomplete argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (chunk_size == 0) chunk_size = 64u * 1024u;
    if (runs < 1) runs = 1;

    uint8_t *unit = build_unit();
    if (unit == NULL) return 2;
    uint64_t frame_count = target_bytes / FRAME_UNIT_SIZE;
    if (frame_count == 0) frame_count = 1;
    uint64_t stream_bytes = frame_count * FRAME_UNIT_SIZE;
    uint8_t *stream = (uint8_t *)malloc((size_t)stream_bytes);
    if (stream == NULL) {
        fprintf(stderr, "out of memory for benchmark stream\n");
        free(unit);
        return 2;
    }
    for (uint64_t frame = 0; frame < frame_count; ++frame) {
        memcpy(stream + frame * FRAME_UNIT_SIZE, unit, FRAME_UNIT_SIZE);
    }
    free(unit);

    double best_mbps = 0.0;
    double best_seconds = 0.0;
    double total_mbps = 0.0;
    uint64_t observed_frames = 0;
    uint64_t observed_blocks = 0;
    int observed_bad = 0;

    for (int run = 0; run < runs; ++run) {
        bench_context context = {0};
        zfn_options options;
        zfn_options_default(&options);
        options.on_event = bench_event;
        options.user_data = &context;
        zfn_navigator *navigator = zfn_create(&options);
        if (navigator == NULL) {
            fprintf(stderr, "cannot create navigator\n");
            free(stream);
            return 2;
        }

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (uint64_t offset = 0; offset < stream_bytes; offset += chunk_size) {
            size_t take = (size_t)((stream_bytes - offset < chunk_size)
                                       ? stream_bytes - offset : chunk_size);
            zfn_status status = zfn_feed(navigator, stream + offset, take);
            if (status != ZFN_OK) {
                fprintf(stderr, "benchmark feed failed: %s\n",
                        zfn_status_name(status));
                zfn_destroy(navigator);
                free(stream);
                return 2;
            }
        }
        zfn_status finish = zfn_finish(navigator);
        clock_gettime(CLOCK_MONOTONIC, &end);

        zfn_stats stats;
        zfn_stats_get(navigator, &stats);
        zfn_destroy(navigator);

        if (finish != ZFN_OK || context.bad_events != 0 ||
            stats.frame_count != frame_count ||
            stats.block_count != frame_count * BLOCK_COUNT_PER_FRAME) {
            fprintf(stderr,
                    "benchmark correctness failed finish=%d frames=%llu/%llu "
                    "blocks=%llu/%llu bad=%llu\n",
                    (int)finish, (unsigned long long)stats.frame_count,
                    (unsigned long long)frame_count,
                    (unsigned long long)stats.block_count,
                    (unsigned long long)(frame_count * BLOCK_COUNT_PER_FRAME),
                    (unsigned long long)context.bad_events);
            free(stream);
            return 1;
        }

        double seconds = elapsed_seconds(&start, &end);
        double mbps = (double)stream_bytes / 1000000.0 / seconds;
        total_mbps += mbps;
        if (mbps > best_mbps) {
            best_mbps = mbps;
            best_seconds = seconds;
        }
        observed_frames = stats.frame_count;
        observed_blocks = stats.block_count;
        observed_bad = (int)stats.bad_packet_count;
        printf("run %d: %.3f s, %.2f MB/s (%.2f MiB/s)\n", run + 1, seconds,
               mbps, mbps * 1000000.0 / (1024.0 * 1024.0));
    }

    size_t state_bytes = zfn_navigator_size();
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int passed = best_mbps >= THROUGHPUT_GATE_MBPS &&
                 state_bytes < ZFN_NAVIGATOR_LIMIT_BYTES &&
                 observed_bad == 0;
    double mean_mbps = total_mbps / runs;

    printf("best=%.2f MB/s gate=%.0f MB/s state=%zu bytes gate=%u passed=%s\n",
           best_mbps, THROUGHPUT_GATE_MBPS, state_bytes,
           (unsigned)ZFN_NAVIGATOR_LIMIT_BYTES, passed ? "yes" : "no");
    int report_rc = write_report(report_path, stream_bytes, chunk_size, runs,
                                 best_mbps, mean_mbps, best_seconds,
                                 observed_frames, observed_blocks, state_bytes,
                                 passed, cpus);
    free(stream);
    if (report_rc != 0) return report_rc;
    return passed ? 0 : 1;
}
