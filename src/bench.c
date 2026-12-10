#include "ubbp.h"
#include "workload.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define TARGET_THROUGHPUT_BYTES_PER_SECOND 80000000.0
#define TARGET_STATE_BYTES 65536u

typedef struct bench_counters {
    uint64_t events;
    uint64_t pairs;
    uint64_t diagnostics;
} bench_counters;

static int count_event(void *user_data, const ubbp_event *event) {
    bench_counters *counters = (bench_counters *)user_data;
    counters->events += 1;
    if (event->type == UBBP_EVENT_PAIR) counters->pairs += 1;
    if (event->type == UBBP_EVENT_DIAGNOSTIC) counters->diagnostics += 1;
    return 0;
}

static double now_seconds(void) {
    struct timespec timestamp;
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return (double)timestamp.tv_sec + (double)timestamp.tv_nsec / 1000000000.0;
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left;
    double b = *(const double *)right;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

static int write_report(const char *path, uint32_t blocks, size_t chunk_size,
                        uint32_t runs, const double *seconds,
                        const double *mbps, const double *mibps,
                        const uint64_t *events, const size_t *state_bytes) {
    FILE *stream = path == NULL ? stdout : fopen(path, "w");
    if (stream == NULL) {
        fprintf(stderr, "ubbp-bench: cannot write %s: %s\n", path, strerror(errno));
        return 1;
    }

    double sorted_mbps[runs];
    memcpy(sorted_mbps, mbps, runs * sizeof(double));
    qsort(sorted_mbps, runs, sizeof(double), compare_double);
    double median_mbps = runs % 2 == 1
        ? sorted_mbps[runs / 2]
        : (sorted_mbps[runs - 1] + sorted_mbps[runs]) / 2.0;
    double best_mbps = sorted_mbps[runs - 1];

    size_t maximum_state = 0;
    for (uint32_t i = 0; i < runs; i += 1) {
        if (state_bytes[i] > maximum_state) maximum_state = state_bytes[i];
    }

    uint64_t input_bytes = (uint64_t)blocks * UBBP_WORKLOAD_BLOCK_BYTES;
    int throughput_passed = median_mbps >= TARGET_THROUGHPUT_BYTES_PER_SECOND / 1000000.0;
    int memory_passed = maximum_state < TARGET_STATE_BYTES;

    fprintf(stream, "{\n");
    fprintf(stream, "  \"schema\": \"ubbp-benchmark/1\",\n");
    fprintf(stream, "  \"generated_at_unix\": %ld,\n", (long)time(NULL));
    fprintf(stream, "  \"cpu_count\": %ld,\n", (long)sysconf(_SC_NPROCESSORS_ONLN));
    fprintf(stream, "  \"workload\": {\n");
    fprintf(stream, "    \"shape\": \"balanced_unicode_brackets_and_bidi_controls\",\n");
    fprintf(stream, "    \"block_bytes\": %u,\n", UBBP_WORKLOAD_BLOCK_BYTES);
    fprintf(stream, "    \"blocks\": %u,\n", blocks);
    fprintf(stream, "    \"input_bytes\": %llu,\n", (unsigned long long)input_bytes);
    fprintf(stream, "    \"chunk_bytes\": %zu\n", chunk_size);
    fprintf(stream, "  },\n");
    fprintf(stream, "  \"runs\": [\n");
    for (uint32_t i = 0; i < runs; i += 1) {
        fprintf(stream, "    {\"run\": %u, \"seconds\": %.9f, \"mb_per_s\": %.3f, "
                        "\"mib_per_s\": %.3f, \"events\": %llu, "
                        "\"parser_state_bytes\": %zu}%s\n",
                i + 1, seconds[i], mbps[i], mibps[i],
                (unsigned long long)events[i], state_bytes[i],
                i + 1 == runs ? "" : ",");
    }
    fprintf(stream, "  ],\n");
    fprintf(stream, "  \"summary\": {\n");
    fprintf(stream, "    \"median_mb_per_s\": %.3f,\n", median_mbps);
    fprintf(stream, "    \"best_mb_per_s\": %.3f,\n", best_mbps);
    fprintf(stream, "    \"median_mib_per_s\": %.3f,\n",
            median_mbps * 1000000.0 / 1048576.0);
    fprintf(stream, "    \"parser_state_bytes_max\": %zu,\n", maximum_state);
    fprintf(stream, "    \"gate_throughput_mb_per_s\": 80.0,\n");
    fprintf(stream, "    \"gate_memory_bytes\": %u,\n", TARGET_STATE_BYTES);
    fprintf(stream, "    \"throughput_passed\": %s,\n", throughput_passed ? "true" : "false");
    fprintf(stream, "    \"memory_passed\": %s,\n", memory_passed ? "true" : "false");
    fprintf(stream, "    \"passed\": %s\n", (throughput_passed && memory_passed) ? "true" : "false");
    fprintf(stream, "  }\n");
    fprintf(stream, "}\n");

    if (path != NULL) fclose(stream);
    return (throughput_passed && memory_passed) ? 0 : 2;
}

int main(int argc, char **argv) {
    uint32_t blocks = 2048;
    size_t chunk_size = 65536;
    uint32_t runs = 7;
    const char *json_path = "artifacts/benchmark-report.json";

    for (int i = 1; i < argc; i += 1) {
        if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
            chunk_size = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: ubbp-bench [--blocks N] [--chunk BYTES] [--runs N] [--json PATH]\n");
            return 0;
        } else {
            fprintf(stderr, "ubbp-bench: unknown argument: %s\n", argv[i]);
            return 1;
        }
    }
    if (blocks == 0 || runs == 0 || chunk_size == 0) {
        fprintf(stderr, "ubbp-bench: blocks, runs and chunk must be positive\n");
        return 1;
    }

    uint8_t block[UBBP_WORKLOAD_BLOCK_BYTES];
    ubbp_build_workload_block(block, sizeof(block));

    double *seconds = calloc(runs, sizeof(*seconds));
    double *mbps = calloc(runs, sizeof(*mbps));
    double *mibps = calloc(runs, sizeof(*mibps));
    uint64_t *event_counts = calloc(runs, sizeof(*event_counts));
    size_t *state_bytes = calloc(runs, sizeof(*state_bytes));
    if (seconds == NULL || mbps == NULL || mibps == NULL ||
        event_counts == NULL || state_bytes == NULL) {
        fprintf(stderr, "ubbp-bench: out of memory\n");
        return 1;
    }

    uint64_t input_bytes = (uint64_t)blocks * UBBP_WORKLOAD_BLOCK_BYTES;
    for (uint32_t run = 0; run < runs; run += 1) {
        ubbp_parser *parser = ubbp_parser_new(NULL);
        bench_counters counters = {0};
        if (parser == NULL) {
            fprintf(stderr, "ubbp-bench: cannot create parser\n");
            return 1;
        }

        double start = now_seconds();
        for (uint32_t block_index = 0; block_index < blocks; block_index += 1) {
            size_t offset = 0;
            while (offset < sizeof(block)) {
                size_t length = sizeof(block) - offset;
                if (length > chunk_size) length = chunk_size;
                ubbp_status status = ubbp_feed(parser, block + offset, length,
                                                count_event, &counters);
                if (status != UBBP_OK) {
                    fprintf(stderr, "ubbp-bench: feed failed: %s\n",
                            ubbp_status_name(status));
                    return 1;
                }
                offset += length;
            }
        }
        ubbp_status status = ubbp_finish(parser, count_event, &counters);
        double elapsed = now_seconds() - start;
        if (status != UBBP_OK) {
            fprintf(stderr, "ubbp-bench: finish failed: %s\n",
                    ubbp_status_name(status));
            return 1;
        }

        seconds[run] = elapsed;
        mbps[run] = (double)input_bytes / elapsed / 1000000.0;
        mibps[run] = (double)input_bytes / elapsed / 1048576.0;
        event_counts[run] = counters.events;
        state_bytes[run] = ubbp_state_bytes(parser);
        printf("run %u: %.3f MB/s (%.3f MiB/s), %llu events, %zu parser bytes\n",
               run + 1, mbps[run], mibps[run],
               (unsigned long long)counters.events, state_bytes[run]);
        ubbp_parser_free(parser);
    }

    int report_status = write_report(json_path, blocks, chunk_size, runs,
                                      seconds, mbps, mibps, event_counts, state_bytes);
    free(seconds);
    free(mbps);
    free(mibps);
    free(event_counts);
    free(state_bytes);
    return report_status;
}
