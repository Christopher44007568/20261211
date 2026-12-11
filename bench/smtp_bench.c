/*
 * smtpstream throughput / memory gate benchmark.
 *
 * Generates a deterministic repeating stream of DATA + BDAT messages
 * (dot stuffing, CRLF/LF/CR endings, overlong lines, multi-chunk BDAT),
 * feeds it through the library in fixed chunks with a checksum sink, and
 * reports MB/s plus the fixed per-connection state size.  A second pass
 * with a different chunk size must reproduce the checksums and counts.
 */
#include "smtpstream/smtp.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_reserve(Buf *b, size_t need) {
    if (b->len + need <= b->cap) return;
    size_t cap = b->cap ? b->cap : 4096;
    while (cap < b->len + need) cap *= 2;
    uint8_t *p = (uint8_t *)realloc(b->data, cap);
    if (!p) { fprintf(stderr, "OOM building corpus\n"); exit(2); }
    b->data = p;
    b->cap = cap;
}

static void buf_put(Buf *b, const void *p, size_t n) {
    buf_reserve(b, n);
    memcpy(b->data + b->len, p, n);
    b->len += n;
}

static void buf_str(Buf *b, const char *s) { buf_put(b, s, strlen(s)); }

static void fill_pattern(uint8_t *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++)
        p[i] = (uint8_t)((i * 37u + seed * 131u + (unsigned)(i >> 8)) & 0xffu);
}

/* Cheap streaming fold used by the throughput sink.  It is a real per-byte
 * consumer (so the compiler cannot eliminate the parse work) but is much
 * lighter than a cryptographic-style hash; exact byte equivalence across
 * chunkings is additionally covered by the Python differential fuzzer. */
static uint64_t fold_checksum(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h = (h << 5) | (h >> 59);
        h += p[i];
    }
    return h;
}

typedef struct {
    uint64_t body_hash;
    uint64_t dec_hash;
    uint64_t body_bytes;
    uint64_t dec_bytes;
    uint64_t messages;
} Sink;

static void sink_body(void *user, const smtp_message *m, const uint8_t *d, size_t n) {
    Sink *s = (Sink *)user;
    s->body_hash = fold_checksum(s->body_hash, d, n);
    s->body_bytes += n;
    (void)m;
}
static void sink_decoded(void *user, const smtp_message *m, const uint8_t *d, size_t n) {
    Sink *s = (Sink *)user;
    s->dec_hash = fold_checksum(s->dec_hash, d, n);
    s->dec_bytes += n;
    (void)m;
}
static void sink_end(void *user, const smtp_message *m) {
    Sink *s = (Sink *)user;
    if (m->status == SMTP_OK) s->messages++;
}
static void sink_error(void *user, int code, uint64_t offset, const char *detail) {
    (void)user; (void)code; (void)offset; (void)detail;
    fprintf(stderr, "bench: unexpected parser error %s at %" PRIu64 "\n",
            smtp_status_name(code), offset);
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Build one self-contained block ending on a message boundary. */
static Buf build_block(void) {
    Buf b = {0};
    uint8_t tmp[8192];

    buf_str(&b, "DATA\r\n");
    buf_str(&b, "Subject: benchmark stream\r\n");
    buf_str(&b, "From: sender@example.com\r\n");
    buf_str(&b, "X-Long-Line: ");
    memset(tmp, 'x', sizeof(tmp));
    for (int i = 0; i < 4; i++) buf_put(&b, tmp, sizeof(tmp)); /* 32 KiB line */
    buf_str(&b, "\r\n");
    buf_str(&b, "..dot-stuffed-line\r\n");
    buf_str(&b, "plain line with . dots mid-line\r\n");
    buf_str(&b, "lf-ending\n");
    buf_str(&b, "cr-ending\r");
    buf_str(&b, "....\r\n");
    buf_str(&b, ".\r\n");

    buf_str(&b, "MAIL FROM:<bench@example.com>\r\n");
    buf_str(&b, "RCPT TO:<rcpt@example.com>\r\n");

    buf_str(&b, "BDAT 100\r\n");
    fill_pattern(tmp, 100, 1); buf_put(&b, tmp, 100);
    buf_str(&b, "BDAT 200\r\n");
    fill_pattern(tmp, 200, 2); buf_put(&b, tmp, 200);
    buf_str(&b, "BDAT 500 LAST\r\n");
    fill_pattern(tmp, 500, 3); buf_put(&b, tmp, 500);

    buf_str(&b, "DATA\n");
    buf_str(&b, "second message\n");
    buf_str(&b, "..leading dot\n");
    buf_str(&b, "mixed\r\nline\nend\r");
    buf_str(&b, ".\n");

    buf_str(&b, "BDAT 4096 LAST\r\n");
    size_t off = 0;
    while (off < 4096) {
        size_t n = sizeof(tmp) < 4096 - off ? sizeof(tmp) : 4096 - off;
        fill_pattern(tmp, n, (unsigned)(off + 7));
        buf_put(&b, tmp, n);
        off += n;
    }
    return b;
}

static int run_pass(const uint8_t *data, size_t n, size_t chunk, Sink *sink, double *elapsed) {
    smtp_callbacks cb = {sink_body, sink_decoded, NULL, sink_end, sink_error, sink};
    double t0 = now_seconds();
    smtp_parser *p = smtp_new(&cb, SMTP_MODE_STREAM);
    if (!p) return -1;
    size_t pos = 0;
    while (pos < n) {
        size_t take = n - pos < chunk ? n - pos : chunk;
        if (smtp_feed(p, data + pos, take) != SMTP_OK) { smtp_free(p); return -2; }
        pos += take;
    }
    int rc = smtp_finish(p);
    smtp_free(p);
    double t1 = now_seconds();
    if (elapsed) *elapsed = t1 - t0;
    return rc;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    size_t requested = 268435456;
    size_t chunk = 65536;
    int runs = 5;
    double gate = 800.0;
    const char *report_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bytes") == 0 && i + 1 < argc) requested = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) chunk = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--require-mb-s") == 0 && i + 1 < argc) gate = atof(argv[++i]);
        else if (strcmp(argv[i], "--report") == 0 && i + 1 < argc) report_path = argv[++i];
        else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: smtp_bench [--bytes N] [--chunk N] [--runs R] "
                   "[--require-mb-s M] [--report PATH]\n");
            return 0;
        } else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 3; }
    }
    if (chunk == 0) chunk = 65536;
    if (runs < 1) runs = 1;

    Buf block = build_block();
    size_t repeats = requested / block.len;
    if (repeats < 1) repeats = 1;
    size_t total = repeats * block.len;
    uint8_t *stream = (uint8_t *)malloc(total);
    if (!stream) { fprintf(stderr, "OOM allocating %zu bytes\n", total); return 2; }
    for (size_t r = 0; r < repeats; r++)
        memcpy(stream + r * block.len, block.data, block.len);

    printf("corpus block=%zu bytes, repeats=%zu, total=%.1f MiB, chunk=%zu\n",
           block.len, repeats, total / 1048576.0, chunk);

    Sink reference_sink;
    memset(&reference_sink, 0, sizeof(reference_sink));
    double ref_time = 0;
    int rc = run_pass(stream, total, chunk, &reference_sink, &ref_time);
    if (rc != SMTP_OK) { fprintf(stderr, "reference pass rc=%d\n", rc); return 2; }
    double ref_mb_s = (double)total / ref_time / 1e6;
    printf("reference pass: %.1f MB/s messages=%" PRIu64 " body=%" PRIu64
           " decoded=%" PRIu64 "\n", ref_mb_s, reference_sink.messages,
           reference_sink.body_bytes, reference_sink.dec_bytes);

    double times[32];
    if (runs > 32) runs = 32;
    double best_mb = 0, worst_mb = 1e100;
    for (int r = 0; r < runs; r++) {
        Sink s; memset(&s, 0, sizeof(s));
        double el = 0;
        int rrc = run_pass(stream, total, chunk, &s, &el);
        if (rrc != SMTP_OK) { fprintf(stderr, "timed pass rc=%d\n", rrc); return 2; }
        if (s.body_hash != reference_sink.body_hash ||
            s.dec_hash != reference_sink.dec_hash ||
            s.messages != reference_sink.messages ||
            s.body_bytes != reference_sink.body_bytes ||
            s.dec_bytes != reference_sink.dec_bytes) {
            fprintf(stderr, "timed run %d checksum/count mismatch\n", r);
            return 2;
        }
        double mb = (double)total / el / 1e6;
        times[r] = el;
        if (mb > best_mb) best_mb = mb;
        if (mb < worst_mb) worst_mb = mb;
        printf("  run %d: %.3f s  %.1f MB/s (%.1f MiB/s)\n", r + 1, el, mb,
               (double)total / el / 1048576.0);
    }
    double sorted[32];
    memcpy(sorted, times, (size_t)runs * sizeof(double));
    qsort(sorted, (size_t)runs, sizeof(double), cmp_double);
    double median_time = sorted[runs / 2];
    double median_mb = (double)total / median_time / 1e6;

    /* Different chunk size must reproduce the exact report. */
    Sink verify; memset(&verify, 0, sizeof(verify));
    double verify_time = 0;
    rc = run_pass(stream, total, chunk == 1024 ? 4096 : 1024, &verify, &verify_time);
    int split_ok = rc == SMTP_OK &&
                   verify.body_hash == reference_sink.body_hash &&
                   verify.dec_hash == reference_sink.dec_hash &&
                   verify.messages == reference_sink.messages;
    size_t verify_chunk = chunk == 1024 ? 4096u : 1024u;
    printf("split/chunk verify (chunk=%zu): %s (%.1f MB/s)\n",
           verify_chunk, split_ok ? "PASS" : "FAIL",
           (double)total / verify_time / 1e6);

    size_t state_size = smtp_state_size();
    int state_pass = state_size < SMTP_STATE_LIMIT;
    int throughput_pass = median_mb >= gate;
    int all_pass = split_ok && state_pass && throughput_pass;

    printf("gate: median=%.1f MB/s best=%.1f MB/s limit=%.0f MB/s -> %s\n",
           median_mb, best_mb, gate, throughput_pass ? "PASS" : "FAIL");
    printf("state: sizeof(smtp_parser)=%zu < %zu -> %s\n", state_size,
           (size_t)SMTP_STATE_LIMIT, state_pass ? "PASS" : "FAIL");
    printf("BENCH %s\n", all_pass ? "ALL GATES PASS" : "GATE FAILURE");

    if (report_path) {
        FILE *f = fopen(report_path, "wb");
        if (!f) { perror("report"); return 2; }
        fprintf(f, "{\n");
        fprintf(f, "  \"schema\": \"smtpstream-bench/v1\",\n");
        fprintf(f, "  \"timestamp_unix\": %ld,\n", (long)time(NULL));
        fprintf(f, "  \"cpu_count\": %ld,\n", sysconf(_SC_NPROCESSORS_ONLN));
        fprintf(f, "  \"bytes_requested\": %zu,\n", requested);
        fprintf(f, "  \"bytes_actual\": %zu,\n", total);
        fprintf(f, "  \"block_bytes\": %zu,\n", block.len);
        fprintf(f, "  \"repeats\": %zu,\n", repeats);
        fprintf(f, "  \"chunk_size\": %zu,\n", chunk);
        fprintf(f, "  \"runs\": %d,\n", runs);
        fprintf(f, "  \"throughput_mb_s\": {\"median\": %.3f, \"best\": %.3f, \"worst\": %.3f},\n",
                median_mb, best_mb, worst_mb == 1e100 ? 0 : worst_mb);
        fprintf(f, "  \"throughput_mib_s_median\": %.3f,\n",
                (double)total / median_time / 1048576.0);
        fprintf(f, "  \"gate_mb_s\": %.1f,\n", gate);
        fprintf(f, "  \"throughput_gate_pass\": %s,\n", throughput_pass ? "true" : "false");
        fprintf(f, "  \"state_size_bytes\": %zu,\n", state_size);
        fprintf(f, "  \"state_limit_bytes\": %zu,\n", (size_t)SMTP_STATE_LIMIT);
        fprintf(f, "  \"state_gate_pass\": %s,\n", state_pass ? "true" : "false");
        fprintf(f, "  \"chunk_split_check_pass\": %s,\n", split_ok ? "true" : "false");
        fprintf(f, "  \"messages\": %" PRIu64 ",\n", reference_sink.messages);
        fprintf(f, "  \"body_bytes\": %" PRIu64 ",\n", reference_sink.body_bytes);
        fprintf(f, "  \"decoded_bytes\": %" PRIu64 ",\n", reference_sink.dec_bytes);
        fprintf(f, "  \"body_checksum\": \"%016llx\",\n",
                (unsigned long long)reference_sink.body_hash);
        fprintf(f, "  \"decoded_checksum\": \"%016llx\"\n",
                (unsigned long long)reference_sink.dec_hash);
        fprintf(f, "}\n");
        fclose(f);
        printf("report written to %s\n", report_path);
    }

    free(stream);
    free(block.data);
    return all_pass ? 0 : 1;
}
